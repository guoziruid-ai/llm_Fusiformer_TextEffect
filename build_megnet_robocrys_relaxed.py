#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a Robocrys-enriched MEGNet dataset using the relaxed matching policy.

Included:
  - First-pass unique_match
  - recovered_strict_primitive
  - recovered_standard_primitive
  - recovered_supercell
  - relaxed_review (included by default)

Excluded:
  - ambiguous_after_recovery
  - no_candidate_after_composition
  - unmatched_after_recovery

The output records preserve all original MEGNet fields and add ONLY `description`.
The original `desc` CFID vector is copied unchanged.

The original split membership is preserved by filtering actual_split_ids.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, TextIO


RECOVERY_INCLUDE = {
    "recovered_strict_primitive",
    "recovered_standard_primitive",
    "recovered_supercell",
    "relaxed_review",
}


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def iter_json_array(path: Path, chunk_size: int = 8 * 1024 * 1024) -> Iterator[dict]:
    """
    Stream a top-level JSON array with Python's stdlib decoder.
    Unlike ijson configurations that reject NaN, json.JSONDecoder accepts
    NaN/Infinity constants by default, matching the source MEGNet file.
    """
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as f:
        buf = ""
        pos = 0
        eof = False

        def read_more() -> bool:
            nonlocal buf, eof
            chunk = f.read(chunk_size)
            if chunk == "":
                eof = True
                return False
            buf += chunk
            return True

        while pos >= len(buf) and not eof:
            read_more()

        while pos < len(buf) and buf[pos].isspace():
            pos += 1

        if pos >= len(buf) or buf[pos] != "[":
            raise ValueError(f"Expected a top-level JSON array in {path}")
        pos += 1

        while True:
            # Skip whitespace and commas between array elements.
            while True:
                while pos < len(buf) and (buf[pos].isspace() or buf[pos] == ","):
                    pos += 1
                if pos < len(buf) or eof:
                    break
                read_more()

            if pos >= len(buf):
                if eof:
                    raise ValueError("Unexpected EOF before closing JSON array")
                read_more()
                continue

            if buf[pos] == "]":
                return

            while True:
                try:
                    obj, end = decoder.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    if eof:
                        excerpt = buf[max(0, pos - 100):pos + 200]
                        raise ValueError(
                            "Could not decode a MEGNet record near: " + repr(excerpt)
                        )
                    read_more()

            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected each MEGNet array item to be an object; got {type(obj)}"
                )

            yield obj
            pos = end

            # Compact consumed text to keep memory bounded.
            if pos >= chunk_size:
                buf = buf[pos:]
                pos = 0


class JsonArrayWriter:
    def __init__(self, path: Path):
        self.path = path
        self.tmp_path = path.with_suffix(path.suffix + ".tmp")
        self.f: Optional[TextIO] = None
        self.first = True
        self.count = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.tmp_path.open("w", encoding="utf-8")
        self.f.write("[\n")
        return self

    def write(self, record: dict) -> None:
        assert self.f is not None
        if not self.first:
            self.f.write(",\n")
        json.dump(
            record,
            self.f,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=True,
        )
        self.first = False
        self.count += 1

    def __exit__(self, exc_type, exc, tb):
        if self.f is not None:
            self.f.write("\n]\n")
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()
        if exc_type is None:
            os.replace(self.tmp_path, self.path)
        return False


def load_splits(path: Path) -> Dict[str, list]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    required = ("train", "validation", "test")
    for key in required:
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Split file must contain list field: {key}")

    split_ids = {k: [str(x) for x in data[k]] for k in required}
    owner: Dict[str, str] = {}
    for split, ids in split_ids.items():
        for mid in ids:
            if mid in owner:
                raise ValueError(
                    f"ID appears in multiple splits: {mid} "
                    f"({owner[mid]} and {split})"
                )
            owner[mid] = split

    logging.info(
        "Original split sizes: train=%d validation=%d test=%d",
        len(split_ids["train"]),
        len(split_ids["validation"]),
        len(split_ids["test"]),
    )
    return split_ids


def get_description(
    conn: sqlite3.Connection,
    robocrys_row_idx: Optional[str],
    supplied_description: Optional[str],
) -> str:
    desc = (supplied_description or "").strip()
    if desc:
        return desc

    if robocrys_row_idx is None or str(robocrys_row_idx).strip() == "":
        return ""

    try:
        row_idx = int(float(robocrys_row_idx))
    except (TypeError, ValueError):
        return ""

    row = conn.execute(
        "SELECT description FROM robocrys WHERE row_idx = ?",
        (row_idx,),
    ).fetchone()
    if row and row[0]:
        return str(row[0]).strip()
    return ""


def load_alignment_map(
    db_path: Path,
    recovery_csv: Path,
    include_relaxed: bool = True,
):
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row

    mapping: Dict[str, dict] = {}
    status_counts = Counter()
    missing_description = []
    duplicate_megnet = []
    duplicate_robocrys = defaultdict(list)

    # First pass: retain only unambiguous unique matches.
    first_rows = conn.execute(
        """
        SELECT megnet_id, robocrys_row_idx, robocrys_id, description
        FROM mp_results
        WHERE status = 'unique_match'
        ORDER BY row_idx
        """
    )

    for row in first_rows:
        mid = str(row["megnet_id"])
        desc = get_description(
            conn,
            row["robocrys_row_idx"],
            row["description"],
        )
        if not desc:
            missing_description.append((mid, "first_pass_unique"))
            continue

        item = {
            "description": desc,
            "robocrys_row_idx": (
                "" if row["robocrys_row_idx"] is None
                else str(row["robocrys_row_idx"])
            ),
            "robocrys_id": row["robocrys_id"] or "",
            "alignment_policy": "first_pass_unique",
        }
        if mid in mapping:
            duplicate_megnet.append(mid)
            continue

        mapping[mid] = item
        status_counts["first_pass_unique"] += 1
        if item["robocrys_row_idx"]:
            duplicate_robocrys[item["robocrys_row_idx"]].append(mid)

    # Second pass: accepted recovery statuses, including relaxed_review.
    include_status = set(RECOVERY_INCLUDE)
    if not include_relaxed:
        include_status.remove("relaxed_review")

    with recovery_csv.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)
        required_fields = {
            "megnet_id", "recovery_status", "robocrys_row_idx",
            "robocrys_id", "description"
        }
        missing = required_fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Recovery audit missing required columns: {sorted(missing)}"
            )

        for row in reader:
            status = (row.get("recovery_status") or "").strip()
            if status not in include_status:
                continue

            mid = (row.get("megnet_id") or "").strip()
            if not mid:
                continue

            desc = get_description(
                conn,
                row.get("robocrys_row_idx"),
                row.get("description"),
            )
            if not desc:
                missing_description.append((mid, status))
                continue

            # First-pass unique matches always take precedence.
            if mid in mapping:
                duplicate_megnet.append(mid)
                continue

            item = {
                "description": desc,
                "robocrys_row_idx": (
                    row.get("robocrys_row_idx") or ""
                ).strip(),
                "robocrys_id": (row.get("robocrys_id") or "").strip(),
                "alignment_policy": status,
            }
            mapping[mid] = item
            status_counts[status] += 1
            if item["robocrys_row_idx"]:
                duplicate_robocrys[item["robocrys_row_idx"]].append(mid)

    conn.close()

    duplicate_robocrys_groups = {
        k: v for k, v in duplicate_robocrys.items() if len(v) > 1
    }

    return (
        mapping,
        status_counts,
        missing_description,
        duplicate_megnet,
        duplicate_robocrys_groups,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build relaxed-policy MEGNet + Robocrys dataset."
    )
    parser.add_argument("--megnet", default="data/megnet.json")
    parser.add_argument(
        "--first-pass-db",
        default="data/alignment_megnet/megnet_robocrys.sqlite",
    )
    parser.add_argument(
        "--recovery-audit",
        default="data/alignment_megnet/residual_v1/recovery_audit.csv",
    )
    parser.add_argument(
        "--split-file",
        default="data/dataset_splits/actual_split_ids.json",
    )
    parser.add_argument(
        "--output-dir",
        default="data/megnet_robocrys_relaxed_v1",
    )
    parser.add_argument(
        "--exclude-relaxed",
        action="store_true",
        help="Exclude relaxed_review records; default is to include them.",
    )
    parser.add_argument(
        "--write-split-json",
        action="store_true",
        help="Also write train.json, validation.json, test.json. "
             "This duplicates data and requires additional disk space.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing outputs in output directory.",
    )
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()

    setup_logging()

    megnet_path = Path(args.megnet).resolve()
    db_path = Path(args.first_pass_db).resolve()
    recovery_csv = Path(args.recovery_audit).resolve()
    split_path = Path(args.split_file).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in (megnet_path, db_path, recovery_csv, split_path):
        if not p.exists():
            raise FileNotFoundError(p)

    output_json = out_dir / "megnet_with_robocrys_relaxed.json"
    split_json = out_dir / "actual_split_ids_matched.json"
    split_indices_json = out_dir / "actual_split_indices_matched.json"
    audit_csv = out_dir / "alignment_merge_audit.csv"
    duplicate_csv = out_dir / "duplicate_robocrys_usage.csv"
    manifest_json = out_dir / "merge_manifest.json"

    outputs = [
        output_json, split_json, split_indices_json,
        audit_csv, duplicate_csv, manifest_json,
    ]
    if args.write_split_json:
        outputs.extend([
            out_dir / "train.json",
            out_dir / "validation.json",
            out_dir / "test.json",
        ])

    existing = [str(p) for p in outputs if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output files already exist; use a new --output-dir or --overwrite:\n"
            + "\n".join(existing)
        )

    logging.info("=" * 78)
    logging.info("MEGNet + ROBOCRYS RELAXED-POLICY DATASET BUILD")
    logging.info("MEGNet: %s", megnet_path)
    logging.info("First-pass DB: %s", db_path)
    logging.info("Recovery audit: %s", recovery_csv)
    logging.info("Original split: %s", split_path)
    logging.info("Output directory: %s", out_dir)
    logging.info("Include relaxed_review: %s", not args.exclude_relaxed)
    logging.info("=" * 78)

    split_ids = load_splits(split_path)
    split_owner = {
        mid: split
        for split, ids in split_ids.items()
        for mid in ids
    }

    (
        alignment,
        alignment_status_counts,
        missing_description,
        duplicate_megnet,
        duplicate_robocrys_groups,
    ) = load_alignment_map(
        db_path,
        recovery_csv,
        include_relaxed=not args.exclude_relaxed,
    )

    logging.info("Alignment records with non-empty descriptions: %d", len(alignment))
    logging.info("Alignment source counts:")
    for key, value in sorted(alignment_status_counts.items()):
        logging.info("  %-35s %d", key, value)

    logging.info("Missing descriptions skipped: %d", len(missing_description))
    logging.info("Duplicate MEGNet mappings skipped: %d", len(duplicate_megnet))
    logging.info(
        "Robocrys records reused across multiple MEGNet IDs: %d groups",
        len(duplicate_robocrys_groups),
    )

    split_matched = {"train": [], "validation": [], "test": []}
    split_indices = {"train": [], "validation": [], "test": []}
    split_counts = Counter()
    output_status_counts = Counter()
    all_ids = set()
    matched_ids = set()
    rows_written = 0
    rows_without_split = []

    split_writers = {}
    try:
        with JsonArrayWriter(output_json) as merged_writer:
            if args.write_split_json:
                for split in ("train", "validation", "test"):
                    split_writers[split] = JsonArrayWriter(
                        out_dir / f"{split}.json"
                    )
                # Enter the split writers manually through ExitStack-like handling.
                for writer in split_writers.values():
                    writer.__enter__()

            with audit_csv.open(
                "w", newline="", encoding="utf-8"
            ) as af:
                audit_writer = csv.DictWriter(
                    af,
                    fieldnames=[
                        "megnet_row_idx",
                        "megnet_id",
                        "split",
                        "robocrys_row_idx",
                        "robocrys_id",
                        "alignment_policy",
                    ],
                )
                audit_writer.writeheader()

                for row_idx, record in enumerate(iter_json_array(megnet_path)):
                    mid_value = record.get("id")
                    if mid_value is None:
                        raise ValueError(
                            f"MEGNet record at row {row_idx} has no 'id'"
                        )
                    mid = str(mid_value)

                    if mid in all_ids:
                        raise ValueError(f"Duplicate MEGNet ID in source: {mid}")
                    all_ids.add(mid)

                    match = alignment.get(mid)
                    if match is None:
                        continue

                    # Preserve every original field; add only description.
                    enriched = dict(record)
                    enriched["description"] = match["description"]

                    merged_index = merged_writer.count
                    merged_writer.write(enriched)
                    rows_written += 1
                    matched_ids.add(mid)

                    split = split_owner.get(mid)
                    if split is None:
                        rows_without_split.append(mid)
                    else:
                        split_matched[split].append(mid)
                        split_indices[split].append(merged_index)
                        split_counts[split] += 1
                        if args.write_split_json:
                            split_writers[split].write(enriched)

                    output_status_counts[match["alignment_policy"]] += 1

                    audit_writer.writerow({
                        "megnet_row_idx": row_idx,
                        "megnet_id": mid,
                        "split": split or "",
                        "robocrys_row_idx": match["robocrys_row_idx"],
                        "robocrys_id": match["robocrys_id"],
                        "alignment_policy": match["alignment_policy"],
                    })

                    if (row_idx + 1) % args.progress_every == 0:
                        logging.info(
                            "Scanned=%d matched=%d train=%d validation=%d test=%d",
                            row_idx + 1,
                            rows_written,
                            split_counts["train"],
                            split_counts["validation"],
                            split_counts["test"],
                        )

    finally:
        for writer in split_writers.values():
            if writer.f is not None:
                writer.__exit__(None, None, None)

    # Write filtered split membership and indices relative to merged dataset.
    with split_json.open("w", encoding="utf-8") as f:
        json.dump(split_matched, f, ensure_ascii=False, indent=2)

    with split_indices_json.open("w", encoding="utf-8") as f:
        json.dump(split_indices, f, ensure_ascii=False, indent=2)

    # Separate report: do not add provenance/status fields to dataset records.
    with duplicate_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["robocrys_row_idx", "megnet_ids", "reuse_count"])
        for robocrys_idx, mids in sorted(duplicate_robocrys_groups.items()):
            writer.writerow([robocrys_idx, ";".join(mids), len(mids)])

    manifest = {
        "policy": {
            "included_first_pass": ["unique_match"],
            "included_recovery": sorted(
                RECOVERY_INCLUDE
                if not args.exclude_relaxed
                else RECOVERY_INCLUDE - {"relaxed_review"}
            ),
            "excluded_recovery": [
                "ambiguous_after_recovery",
                "no_candidate_after_composition",
                "unmatched_after_recovery",
            ],
        },
        "source_files": {
            "megnet": str(megnet_path),
            "first_pass_db": str(db_path),
            "recovery_audit": str(recovery_csv),
            "original_split": str(split_path),
        },
        "source_sha256": {
            "megnet": sha256_file(megnet_path),
            "recovery_audit": sha256_file(recovery_csv),
        },
        "counts": {
            "megnet_source_records": len(all_ids),
            "aligned_records_written": rows_written,
            "unmatched_split_ids": len(rows_without_split),
            "train": split_counts["train"],
            "validation": split_counts["validation"],
            "test": split_counts["test"],
            "alignment_policy_counts": dict(output_status_counts),
            "missing_description_skipped": len(missing_description),
            "duplicate_megnet_mapping_skipped": len(duplicate_megnet),
            "duplicate_robocrys_groups": len(duplicate_robocrys_groups),
        },
        "outputs": {
            "dataset": str(output_json),
            "filtered_split_ids": str(split_json),
            "filtered_split_indices": str(split_indices_json),
            "audit_csv": str(audit_csv),
            "duplicate_robocrys_csv": str(duplicate_csv),
        },
        "record_schema_note": (
            "Original MEGNet fields preserved; only `description` added. "
            "No alignment_source/alignment_status fields added. "
            "Original `desc` CFID vector is unchanged."
        ),
    }

    with manifest_json.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    logging.info("=" * 78)
    logging.info("DATASET BUILD FINISHED")
    logging.info("Source MEGNet records: %d", len(all_ids))
    logging.info("Aligned records: %d", rows_written)
    logging.info(
        "Split counts: train=%d validation=%d test=%d",
        split_counts["train"],
        split_counts["validation"],
        split_counts["test"],
    )
    logging.info(
        "Robocrys duplicate-use groups: %d",
        len(duplicate_robocrys_groups),
    )
    logging.info("Dataset: %s", output_json)
    logging.info("Filtered split IDs: %s", split_json)
    logging.info("Filtered split indices: %s", split_indices_json)
    logging.info("Manifest: %s", manifest_json)
    logging.info("=" * 78)


if __name__ == "__main__":
    main()
