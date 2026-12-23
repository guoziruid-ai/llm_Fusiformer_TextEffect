#!/usr/bin/env python3
"""Create a deterministic, full-coverage random split for the supplied MP+Robocrys dataset.

This is intentionally a NON-CANONICAL split: it is for the current 65,413-record
merged dataset and must not be described as the original 69,239-record MP2018 split.
The split is by unique material ID, after validating every row required by training.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

from data.mp_split_utils import _iter_json_array, get_material_id, sha256_file


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_path', default='./data/dataset_mp2018_formation_energy_robocrys.json')
    p.add_argument('--split_file', default='./splits/mp2018_65413_seed42.json')
    p.add_argument('--target', default='e_form')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ratios', type=float, nargs=3, default=(0.8, 0.1, 0.1),
                   metavar=('TRAIN', 'VAL', 'TEST'))
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    ratios = tuple(float(x) for x in args.ratios)
    if any(x <= 0 for x in ratios) or not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f'Ratios must all be positive and sum to 1.0; got {ratios}')

    data_path = Path(args.data_path).expanduser().resolve()
    split_path = Path(args.split_file).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if split_path.exists() and not args.overwrite:
        raise FileExistsError(f'{split_path} already exists; use --overwrite or choose another path')

    ids = []
    seen = set()
    target_min = float('inf')
    target_max = float('-inf')
    for row_no, item in enumerate(_iter_json_array(data_path)):
        if not isinstance(item, dict):
            raise ValueError(f'Row {row_no} is not a JSON object')
        mid = get_material_id(item)
        if mid is None:
            raise ValueError(f'Missing material ID at row {row_no}')
        if mid in seen:
            raise ValueError(f'Duplicate material ID {mid!r} at row {row_no}')
        seen.add(mid)

        atoms = item.get('atoms')
        if not isinstance(atoms, dict):
            raise ValueError(f'Missing/invalid atoms for {mid}')
        desc = item.get('description')
        if not isinstance(desc, str) or not desc.strip():
            raise ValueError(f'Missing/empty description for {mid}')
        value = item.get(args.target)
        if isinstance(value, bool) or value is None:
            raise ValueError(f'Missing/invalid {args.target} for {mid}: {value!r}')
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Invalid {args.target} for {mid}: {value!r}') from exc
        if not math.isfinite(value):
            raise ValueError(f'Non-finite {args.target} for {mid}: {value!r}')
        target_min = min(target_min, value)
        target_max = max(target_max, value)
        ids.append(mid)

    n = len(ids)
    if n < 3:
        raise ValueError(f'Need at least 3 valid records, found {n}')

    # Floor train and validation; assign the remainder to test so every ID is used once.
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError(f'Split produced an empty subset: {n_train}/{n_val}/{n_test}')

    shuffled = ids.copy()
    random.Random(args.seed).shuffle(shuffled)
    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train:n_train + n_val]
    test_ids = shuffled[n_train + n_val:]

    if len(set(train_ids + val_ids + test_ids)) != n:
        raise RuntimeError('Internal split error: IDs overlap or were lost')

    dataset_hash = sha256_file(data_path)
    manifest = {
        'format_version': 1,
        'dataset_family': 'MP2018-Robocrys-current-dataset',
        'dataset_file': str(data_path),
        'dataset_sha256': dataset_hash,
        'target': args.target,
        'seed': int(args.seed),
        'ratios': list(ratios),
        'raw_count': n,
        'valid_count': n,
        'filtered_counts': {
            'missing_id': 0,
            'duplicate_id': 0,
            'missing_atoms': 0,
            'invalid_target': 0,
            'missing_description': 0,
        },
        'target_min': target_min,
        'target_max': target_max,
        'train_ids': train_ids,
        'val_ids': val_ids,
        'test_ids': test_ids,
        'canonical_mp2018_split': False,
        'split_rule': 'deterministic random shuffle of all valid unique material IDs; random.Random(seed)',
        'note': 'Non-canonical full-coverage split for the current merged MP+Robocrys dataset. Not comparable as an identical split to the original 69,239-record MP2018 split.',
    }

    split_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = split_path.with_name(split_path.name + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, split_path)
    finally:
        tmp.unlink(missing_ok=True)

    print('=' * 72)
    print('MP + ROBOCRYS RANDOM SPLIT CREATED')
    print(f'Dataset       : {data_path}')
    print(f'Dataset SHA256: {dataset_hash}')
    print(f'Valid records : {n:,}')
    print(f'Train/Val/Test: {len(train_ids):,}/{len(val_ids):,}/{len(test_ids):,}')
    print(f'Ratios        : {ratios}')
    print(f'Seed          : {args.seed}')
    print(f'Target range  : [{target_min:.8g}, {target_max:.8g}]')
    print(f'Split file    : {split_path}')
    print('Canonical     : NO (intentionally non-canonical)')
    print('SUCCESS')


if __name__ == '__main__':
    main()
