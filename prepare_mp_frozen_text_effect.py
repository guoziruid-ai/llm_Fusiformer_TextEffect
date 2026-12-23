#!/usr/bin/env python3
"""Prepare MP 2018.6.1 text-effect inputs; preserve original crystal/label/split.
Uses the archived original MEGNet streaming parser and split rule.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path

COUNTS = (60000, 5000, 4239)
SEED = 123

def _iter_records(source):
    """Decode a record at a time, including NaN in unused MEGNet fields."""
    decoder = json.JSONDecoder()
    whitespace = re.compile(r"\s*")
    buffer = ""
    offset = 0

    def next_character():
        nonlocal buffer, offset
        while True:
            offset = whitespace.match(buffer, offset).end()
            if offset < len(buffer):
                return buffer[offset]
            buffer = source.read(1024 * 1024)
            offset = 0
            if not buffer:
                return ""

    if next_character() != "[":
        raise ValueError("Expected megnet.json to contain an array of records")
    offset += 1
    if next_character() != "]":
        while True:
            if next_character() != "{":
                raise ValueError("Expected a MEGNet record")
            while True:
                try:
                    item, offset = decoder.raw_decode(buffer, offset)
                    break
                except json.JSONDecodeError:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        raise
                    buffer = buffer[offset:] + chunk
                    offset = 0
            yield item
            separator = next_character()
            if separator == "]":
                break
            if separator != ",":
                raise ValueError("Expected ',' or ']' after a MEGNet record")
            offset += 1
    offset += 1
    if next_character():
        raise ValueError("Unexpected content after the MEGNet array")



def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        yield from _iter_records(f)


def original_id(row):
    return row.get("id") or row.get("mp_id") or row.get("material_id")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--descriptions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    args = p.parse_args()
    original, descriptions, output, split = (x.expanduser().resolve() for x in (args.original,args.descriptions,args.output,args.split))
    if len({original, descriptions, output, split}) != 4:
        raise ValueError("Input and output paths must be distinct")
    if output.exists() or split.exists():
        raise FileExistsError("Output or split already exists; choose new paths")
    ids = []
    seen = set()
    energies = {}
    for row in rows(original):
        mid = original_id(row)
        if not isinstance(mid, str) or not mid.strip() or mid != mid.strip() or mid in seen:
            raise ValueError(f"Invalid or duplicate original ID: {mid!r}")
        y = row.get("e_form")
        if isinstance(y, bool) or not isinstance(y, (int,float)) or not math.isfinite(y):
            raise ValueError(f"Invalid original e_form: {mid}")
        if not isinstance(row.get("atoms"), dict):
            raise ValueError(f"Missing original atoms: {mid}")
        ids.append(mid); seen.add(mid); energies[mid] = y
    if len(ids) != sum(COUNTS):
        raise ValueError(f"Expected original {sum(COUNTS)} records, got {len(ids)}")
    print(f"Original records: {len(ids):,}", flush=True)
    original_sha = digest(original)
    text_by_id = {}; found = set(); label_differences = 0; text_rows = 0
    for row in rows(descriptions):
        text_rows += 1
        mid = row.get("mp_id") or row.get("id") or row.get("material_id")
        if not isinstance(mid, str) or mid not in seen:
            continue
        if mid in found:
            raise ValueError(f"Duplicate description record for {mid}")
        found.add(mid)
        text = row.get("description")
        if isinstance(text, str) and text.strip():
            text_by_id[mid] = text
        y = row.get("e_form")
        if isinstance(y,(int,float)) and math.isfinite(y) and not math.isclose(y, energies[mid], rel_tol=1e-9, abs_tol=1e-9):
            label_differences += 1
    missing = [mid for mid in ids if mid not in text_by_id]
    print(f"Description source rows: {text_rows:,}; matched nonempty text: {len(text_by_id):,}; missing: {len(missing):,}", flush=True)
    print(f"Matched source labels differing from original (not used): {label_differences:,}", flush=True)
    if missing:
        raise ValueError(f"Missing descriptions; no output written. First 20 IDs: {missing[:20]}")
    shuffled = ids.copy(); random.Random(SEED).shuffle(shuffled)
    ntrain,nval,ntest = COUNTS
    train, val, test = shuffled[:ntrain], shuffled[-(nval+ntest):-ntest], shuffled[-ntest:]
    output.parent.mkdir(parents=True, exist_ok=True); split.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp"); stmp = split.with_name(split.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write("[\n")
            count = 0
            for i,row in enumerate(rows(original)):
                mid = original_id(row)
                if i >= len(ids) or mid != ids[i] or row["e_form"] != energies[mid]:
                    raise ValueError("Original source changed during preparation")
                item = {"mp_id": mid, "atoms": row["atoms"], "e_form": row["e_form"], "description": text_by_id[mid]}
                if "formula" in row:
                    item["formula"] = row["formula"]
                if i: f.write(",\n")
                json.dump(item, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                count += 1
            f.write("\n]\n")
        if count != len(ids) or digest(original) != original_sha:
            raise ValueError("Original source changed during preparation")
        manifest = {"format_version": 1, "dataset_file": str(output), "dataset_sha256": digest(tmp), "target": "e_form", "seed": SEED, "ratios": [v/len(ids) for v in COUNTS], "raw_count": len(ids), "valid_count": len(ids), "filtered_counts": {k:0 for k in ("missing_id","duplicate_id","missing_atoms","invalid_target","missing_description")}, "train_ids": train, "val_ids": val, "test_ids": test, "original_dataset_sha256": original_sha, "original_dataset_file": str(original), "description_source_file": str(descriptions), "description_source_label_differences": label_differences, "split_rule": "original MEGNet JSON order, random.Random(123).shuffle, fixed counts"}
        stmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        os.replace(tmp, output); os.replace(stmp, split)
    finally:
        tmp.unlink(missing_ok=True); stmp.unlink(missing_ok=True)
    print(f"Train/Val/Test: {len(train):,}/{len(val):,}/{len(test):,}")
    print(f"Output: {output}\nSplit: {split}\nDataset SHA256: {manifest['dataset_sha256']}")
    print("SUCCESS: original atoms, e_form and split preserved; text joined by ID.")


if __name__ == "__main__":
    main()
