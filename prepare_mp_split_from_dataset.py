#!/usr/bin/env python3
"""Create the MP2018 split manifest from an already merged Robocrys dataset.

IMPORTANT: Use --confirm_original_megnet_order only if the JSON rows retain the
original MEGNet MP2018.6.1 order. The canonical 60,000/5,000/4,239 split is
formed by random.Random(123).shuffle over IDs in that original row order.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

from data.mp_split_utils import _iter_json_array, get_material_id, sha256_file

COUNTS = (60000, 5000, 4239)
SEED = 123


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_path', required=True, help='Combined dataset JSON with mp_id, atoms, e_form and description')
    p.add_argument('--split_file', required=True)
    p.add_argument('--target', default='e_form')
    p.add_argument('--confirm_original_megnet_order', action='store_true',
                   help='Required acknowledgement: dataset row order matches original MEGNet JSON order')
    args = p.parse_args()
    if not args.confirm_original_megnet_order:
        raise SystemExit(
            'Refusing to label this the canonical MP split without confirmation. '
            'If the combined JSON preserves original megnet.json row order, rerun '
            'with --confirm_original_megnet_order. Otherwise recover the original '
            'MEGNet ordering or use a clearly labelled noncanonical split.'
        )

    data_path = Path(args.data_path).expanduser().resolve()
    split_path = Path(args.split_file).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if split_path.exists():
        raise FileExistsError(f'Split already exists: {split_path}; choose a new path or back it up first')

    ids = []
    seen = set()
    raw_count = 0
    for row_no, item in enumerate(_iter_json_array(data_path)):
        raw_count += 1
        if not isinstance(item, dict):
            raise ValueError(f'Row {row_no} is not a JSON object')
        mid = get_material_id(item)
        if mid is None:
            raise ValueError(f'Missing MP material ID at row {row_no}')
        if mid in seen:
            raise ValueError(f'Duplicate MP material ID {mid!r} at row {row_no}')
        seen.add(mid)
        if not isinstance(item.get('atoms'), dict):
            raise ValueError(f'Missing/invalid atoms for {mid}')
        target = item.get(args.target)
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(float(target)):
            raise ValueError(f'Missing/invalid {args.target} for {mid}')
        desc = item.get('description')
        if not isinstance(desc, str) or not desc.strip():
            raise ValueError(f'Missing/empty description for {mid}')
        ids.append(mid)

    if raw_count != sum(COUNTS):
        raise ValueError(f'Expected {sum(COUNTS):,} MP2018 records; found {raw_count:,}. '
                         'Do not silently filter or force the canonical split.')

    shuffled = ids.copy()
    random.Random(SEED).shuffle(shuffled)
    n_train, n_val, n_test = COUNTS
    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train:n_train+n_val]
    test_ids = shuffled[n_train+n_val:]

    split_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        'format_version': 1,
        'dataset_file': str(data_path),
        'dataset_sha256': sha256_file(data_path),
        'target': args.target,
        'seed': SEED,
        'ratios': [n / raw_count for n in COUNTS],
        'raw_count': raw_count,
        'valid_count': raw_count,
        'filtered_counts': {k: 0 for k in ('missing_id', 'duplicate_id', 'missing_atoms', 'invalid_target', 'missing_description')},
        'train_ids': train_ids,
        'val_ids': val_ids,
        'test_ids': test_ids,
        'original_dataset_sha256': None,
        'original_dataset_file': 'not separately supplied; combined file order user-confirmed',
        'description_source_file': str(data_path),
        'split_rule': 'original MEGNet JSON order (user-confirmed preserved in combined dataset), random.Random(123).shuffle, fixed counts',
    }
    tmp = split_path.with_name(split_path.name + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
            f.write('\n')
        os.replace(tmp, split_path)
    finally:
        tmp.unlink(missing_ok=True)

    print(f'Dataset: {data_path}')
    print(f'Raw/valid: {raw_count:,}/{raw_count:,}')
    print(f'Train/Val/Test: {len(train_ids):,}/{len(val_ids):,}/{len(test_ids):,}')
    print(f'Seed: {SEED}; target: {args.target}')
    print(f'Dataset SHA256: {manifest["dataset_sha256"]}')
    print(f'Split: {split_path}')
    print('SUCCESS: split manifest created; no dataset rows were modified.')


if __name__ == '__main__':
    main()
