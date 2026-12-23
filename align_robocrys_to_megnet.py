#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Align Robocrys descriptions to MEGNet records by crystal-structure matching.

Design:
  * MEGNet is the output/template dataset.
  * Robocrys records are indexed in SQLite by reduced chemical formula.
  * Each MEGNet structure is compared with ALL Robocrys candidates of the
    same reduced formula using pymatgen StructureMatcher.
  * Only a unique structural match receives a description. Ambiguous matches
    are deliberately left without a description.
  * Input JSON arrays are streamed and Python's JSON parser is configured to
    tolerate NaN/Infinity constants found in some MEGNet exports.
  * SQLite checkpoints make matching resumable after interruption.

This script is supplied as an implementation for the user's environment.
It has not been executed against the user's remote datasets; run the smoke
test first and inspect the audit output before full alignment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

try:
    from pymatgen.core import Composition, Lattice, Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
except Exception as exc:
    raise SystemExit(
        "pymatgen is required. Install it in the active environment first."
    ) from exc


SCRIPT_VERSION = "1.0.1"


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def iter_json_array(path: Path, chunk_size: int = 4 * 1024 * 1024) -> Iterator[dict]:
    """
    Stream a top-level JSON array without loading the full dataset into RAM.
    parse_constant maps non-standard NaN/Infinity tokens to None.
    """
    decoder = json.JSONDecoder(parse_constant=lambda _value: None)

    with path.open("r", encoding="utf-8") as f:
        buffer = ""
        started = False
        eof = False

        while True:
            if not started:
                while not buffer and not eof:
                    chunk = f.read(chunk_size)
                    if chunk:
                        buffer += chunk
                    else:
                        eof = True
                buffer = buffer.lstrip("\ufeff \t\r\n")
                if not buffer and eof:
                    raise ValueError(f"{path} is empty")
                if not buffer.startswith("["):
                    raise ValueError(
                        f"{path} must contain a top-level JSON array."
                    )
                buffer = buffer[1:]
                started = True

            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:]
                continue
            if buffer.startswith("]"):
                return

            try:
                item, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                if eof:
                    raise
                chunk = f.read(chunk_size)
                if chunk:
                    buffer += chunk
                else:
                    eof = True
                continue

            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected object in top-level array of {path}, "
                    f"got {type(item).__name__}"
                )
            yield item
            buffer = buffer[end:]


def reduced_formula_from_atoms(atoms: Optional[dict], fallback: Any = None) -> Optional[str]:
    try:
        if isinstance(atoms, dict):
            elements = atoms.get("elements")
            if isinstance(elements, list) and elements:
                counts = Counter(str(x) for x in elements)
                return Composition(dict(counts)).reduced_formula
        if fallback:
            return Composition(str(fallback)).reduced_formula
    except Exception:
        return None
    return None


def structure_from_atoms(atoms: dict) -> Structure:
    if not isinstance(atoms, dict):
        raise ValueError("atoms is not a dictionary")

    lattice_mat = atoms.get("lattice_mat")
    coords = atoms.get("coords")
    elements = atoms.get("elements")

    if not lattice_mat or not coords or not elements:
        raise ValueError("atoms lacks lattice_mat, coords, or elements")
    if len(coords) != len(elements):
        raise ValueError(
            f"coords/elements length mismatch: {len(coords)} vs {len(elements)}"
        )

    lattice = Lattice(lattice_mat)
    cartesian = bool(atoms.get("cartesian", False))
    return Structure(
        lattice=lattice,
        species=[str(x) for x in elements],
        coords=coords,
        coords_are_cartesian=cartesian,
        to_unit_cell=True,
        validate_proximity=False,
    )


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=True)


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def init_db(db_path: Path, megnet_sha: str, robocrys_sha: str) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=120)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-200000")

    conn.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS robocrys (
            row_idx INTEGER PRIMARY KEY,
            mp_id TEXT,
            formula_key TEXT,
            atoms_json TEXT,
            description TEXT,
            e_form REAL,
            nsites INTEGER
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_robocrys_formula "
        "ON robocrys(formula_key)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS mp_results (
            row_idx INTEGER PRIMARY KEY,
            megnet_id TEXT,
            formula_key TEXT,
            status TEXT NOT NULL,
            candidate_count INTEGER NOT NULL DEFAULT 0,
            match_count INTEGER NOT NULL DEFAULT 0,
            robocrys_row_idx INTEGER,
            robocrys_id TEXT,
            robocrys_e_form REAL,
            description TEXT,
            error TEXT
        )
        """
    )

    old_megnet = get_meta(conn, "megnet_sha256")
    old_robocrys = get_meta(conn, "robocrys_sha256")
    if old_megnet and old_megnet != megnet_sha:
        raise RuntimeError(
            "SQLite database was created for a different MEGNet file. "
            "Use a new --work-dir; do not overwrite the old database."
        )
    if old_robocrys and old_robocrys != robocrys_sha:
        raise RuntimeError(
            "SQLite database was created for a different Robocrys file. "
            "Use a new --work-dir; do not overwrite the old database."
        )

    set_meta(conn, "megnet_sha256", megnet_sha)
    set_meta(conn, "robocrys_sha256", robocrys_sha)
    set_meta(conn, "script_version", SCRIPT_VERSION)
    conn.commit()
    return conn


def build_robocrys_index(
    conn: sqlite3.Connection,
    robocrys_path: Path,
    commit_every: int,
) -> int:
    if get_meta(conn, "robocrys_index_ready") == "1":
        count = conn.execute("SELECT COUNT(*) FROM robocrys").fetchone()[0]
        logging.info("Reusing Robocrys SQLite index: %s records", f"{count:,}")
        return int(count)

    logging.info("Building Robocrys formula/structure index...")
    conn.execute("DELETE FROM robocrys")
    conn.commit()

    scanned = 0
    indexed = 0
    skipped = 0
    start = time.perf_counter()
    batch = []

    for row_idx, record in enumerate(iter_json_array(robocrys_path)):
        scanned += 1
        atoms = record.get("atoms")
        formula_key = reduced_formula_from_atoms(atoms, record.get("formula"))
        if not formula_key or not isinstance(atoms, dict):
            skipped += 1
            continue

        elements = atoms.get("elements") or []
        description = record.get("description")
        if not isinstance(description, str):
            description = ""

        try:
            e_form = float(record.get("e_form"))
            if not math.isfinite(e_form):
                e_form = None
        except (TypeError, ValueError):
            e_form = None

        batch.append(
            (
                row_idx,
                str(record.get("mp_id", "")),
                formula_key,
                json_dumps(atoms),
                description,
                e_form,
                len(elements),
            )
        )
        indexed += 1

        if len(batch) >= commit_every:
            conn.executemany(
                """
                INSERT INTO robocrys
                (row_idx, mp_id, formula_key, atoms_json, description, e_form, nsites)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            conn.commit()
            batch.clear()

        if scanned % 5000 == 0:
            logging.info(
                "Robocrys index: scanned=%s indexed=%s skipped=%s elapsed=%.1fs",
                f"{scanned:,}", f"{indexed:,}", f"{skipped:,}",
                time.perf_counter() - start,
            )

    if batch:
        conn.executemany(
            """
            INSERT INTO robocrys
            (row_idx, mp_id, formula_key, atoms_json, description, e_form, nsites)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )
        conn.commit()

    conn.execute("CREATE INDEX IF NOT EXISTS idx_robocrys_formula ON robocrys(formula_key)")
    set_meta(conn, "robocrys_index_ready", "1")
    set_meta(conn, "robocrys_index_count", str(indexed))
    conn.commit()

    logging.info(
        "Robocrys index ready: indexed=%s skipped=%s elapsed=%.1fs",
        f"{indexed:,}", f"{skipped:,}", time.perf_counter() - start,
    )
    return indexed


def make_matcher(args: argparse.Namespace) -> StructureMatcher:
    # primitive_cell=True permits conventional/primitive representations to
    # be compared; scale=False prevents arbitrary volume rescaling from
    # turning physically different cells into a match.
    return StructureMatcher(
        ltol=args.ltol,
        stol=args.stol,
        angle_tol=args.angle_tol,
        primitive_cell=True,
        scale=False,
        attempt_supercell=False,
    )


def match_one(
    conn: sqlite3.Connection,
    record: dict,
    row_idx: int,
    matcher: StructureMatcher,
) -> Tuple[str, Optional[str], int, int, Optional[int], Optional[str], Optional[float], Optional[str]]:
    megnet_id = str(record.get("id", ""))
    atoms = record.get("atoms")
    formula_key = reduced_formula_from_atoms(atoms, record.get("formula"))

    if not formula_key:
        return ("unmatched_formula", megnet_id, 0, 0, None, None, None, "cannot determine reduced formula")

    try:
        mp_structure = structure_from_atoms(atoms)
    except Exception as exc:
        return ("parse_error", megnet_id, 0, 0, None, None, None, f"MEGNet structure parse: {exc}")

    candidates = conn.execute(
        """
        SELECT row_idx, mp_id, atoms_json, description, e_form
        FROM robocrys
        WHERE formula_key=?
        ORDER BY row_idx
        """,
        (formula_key,),
    ).fetchall()

    if not candidates:
        return ("unmatched_formula", megnet_id, 0, 0, None, None, None, None)

    matches = []
    parse_failures = 0

    for candidate in candidates:
        robo_row_idx, robo_id, atoms_json, description, robo_e_form = candidate
        try:
            robo_atoms = json.loads(atoms_json)
            robo_structure = structure_from_atoms(robo_atoms)
            if matcher.fit(mp_structure, robo_structure):
                matches.append(
                    (robo_row_idx, robo_id, description, robo_e_form)
                )
        except Exception:
            parse_failures += 1
            continue

    candidate_count = len(candidates)
    match_count = len(matches)

    if match_count == 1:
        robo_row_idx, robo_id, description, robo_e_form = matches[0]
        return (
            "unique_match", megnet_id, candidate_count, 1,
            robo_row_idx, robo_id, robo_e_form, description,
        )
    if match_count > 1:
        return (
            "ambiguous", megnet_id, candidate_count, match_count,
            None, None, None,
            f"{match_count} structural matches; description intentionally withheld",
        )

    error = f"{parse_failures} candidate structure parse/match errors" if parse_failures else None
    return (
        "unmatched_structure", megnet_id, candidate_count, 0,
        None, None, None, error,
    )


def process_megnet(
    conn: sqlite3.Connection,
    megnet_path: Path,
    matcher: StructureMatcher,
    commit_every: int,
    limit: Optional[int],
) -> int:
    already = conn.execute("SELECT COUNT(*) FROM mp_results").fetchone()[0]
    logging.info("Existing MEGNet results available for resume: %s", f"{already:,}")

    scanned = 0
    newly_processed = 0
    start = time.perf_counter()

    for row_idx, record in enumerate(iter_json_array(megnet_path)):
        if limit is not None and row_idx >= limit:
            break
        scanned += 1

        exists = conn.execute(
            "SELECT 1 FROM mp_results WHERE row_idx=?", (row_idx,)
        ).fetchone()
        if exists:
            continue

        result = match_one(conn, record, row_idx, matcher)
        status, megnet_id, candidate_count, match_count, robo_idx, robo_id, robo_e_form, description_or_error = result

        if status == "unique_match":
            description = description_or_error
            error = None
        elif status == "ambiguous":
            description = None
            error = description_or_error
        else:
            description = None
            error = description_or_error

        formula_key = reduced_formula_from_atoms(record.get("atoms"), record.get("formula"))
        conn.execute(
            """
            INSERT INTO mp_results
            (row_idx, megnet_id, formula_key, status, candidate_count, match_count,
             robocrys_row_idx, robocrys_id, robocrys_e_form, description, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row_idx, megnet_id, formula_key, status, candidate_count,
                match_count, robo_idx, robo_id, robo_e_form, description, error,
            ),
        )
        newly_processed += 1

        if newly_processed % commit_every == 0:
            conn.commit()
            counts = dict(
                conn.execute(
                    "SELECT status, COUNT(*) FROM mp_results GROUP BY status"
                ).fetchall()
            )
            logging.info(
                "MEGNet progress: scanned=%s new=%s totals=%s elapsed=%.1fs",
                f"{scanned:,}", f"{newly_processed:,}", counts,
                time.perf_counter() - start,
            )

    conn.commit()
    logging.info(
        "MEGNet matching pass finished: scanned=%s newly_processed=%s elapsed=%.1fs",
        f"{scanned:,}", f"{newly_processed:,}", time.perf_counter() - start,
    )
    return newly_processed


def export_outputs(
    conn: sqlite3.Connection,
    megnet_path: Path,
    output_path: Path,
    work_dir: Path,
    limit: Optional[int],
    args: argparse.Namespace,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    audit_path = work_dir / "alignment_audit.csv"
    manifest_path = work_dir / "alignment_manifest.json"

    logging.info("Exporting MEGNet-template dataset to %s", output_path)
    exported = 0
    unique = 0

    with temp_path.open("w", encoding="utf-8") as out:
        out.write("[\n")
        first = True
        for row_idx, record in enumerate(iter_json_array(megnet_path)):
            if limit is not None and row_idx >= limit:
                break

            result = conn.execute(
                """
                SELECT status, candidate_count, match_count, robocrys_id,
                       robocrys_e_form, description, error
                FROM mp_results WHERE row_idx=?
                """,
                (row_idx,),
            ).fetchone()

            if result:
                status, candidate_count, match_count, robo_id, robo_e_form, description, error = result
            else:
                status, candidate_count, match_count = "not_processed", 0, 0
                robo_id = robo_e_form = description = error = None

            merged = dict(record)
            merged["description"] = description if status == "unique_match" else None
            merged["robocrys_match_status"] = status
            merged["robocrys_match_count"] = int(match_count)
            merged["robocrys_candidate_count"] = int(candidate_count)
            merged["robocrys_mp_id"] = robo_id
            merged["robocrys_e_form"] = robo_e_form

            if status == "unique_match":
                unique += 1

            if not first:
                out.write(",\n")
            json.dump(merged, out, ensure_ascii=False, allow_nan=True)
            first = False
            exported += 1

        out.write("\n]\n")

    os.replace(temp_path, output_path)

    with audit_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "megnet_row_idx", "megnet_id", "formula_key", "status",
            "candidate_count", "match_count", "robocrys_row_idx",
            "robocrys_id", "robocrys_e_form", "error",
        ])
        writer.writerows(
            conn.execute(
                """
                SELECT row_idx, megnet_id, formula_key, status,
                       candidate_count, match_count, robocrys_row_idx,
                       robocrys_id, robocrys_e_form, error
                FROM mp_results ORDER BY row_idx
                """
            ).fetchall()
        )

    status_counts = dict(
        conn.execute(
            "SELECT status, COUNT(*) FROM mp_results GROUP BY status"
        ).fetchall()
    )
    manifest = {
        "script_version": SCRIPT_VERSION,
        "megnet_input": str(megnet_path.resolve()),
        "output": str(output_path.resolve()),
        "exported_records": exported,
        "unique_matches_in_export": unique,
        "processed_result_counts": status_counts,
        "matcher": {
            "primitive_cell": True,
            "scale": False,
            "attempt_supercell": False,
            "ltol": args.ltol,
            "stol": args.stol,
            "angle_tol": args.angle_tol,
        },
        "notes": [
            "Only unique structural matches receive descriptions.",
            "Ambiguous matches are intentionally left with description=null.",
            "The original MEGNet desc field is preserved unchanged.",
            "Structure matching must be validated with the audit CSV before scientific use.",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logging.info(
        "Export finished: records=%s unique_matches=%s",
        f"{exported:,}", f"{unique:,}",
    )
    logging.info("Audit CSV: %s", audit_path)
    logging.info("Manifest: %s", manifest_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align Robocrys descriptions to MEGNet by crystal structure."
    )
    parser.add_argument("--megnet", default="data/megnet.json")
    parser.add_argument(
        "--robocrys",
        default="data/dataset_mp2018_formation_energy_robocrys.json",
    )
    parser.add_argument("--output", default="data/megnet_with_robocrys.json")
    parser.add_argument("--work-dir", default="data/alignment_megnet")
    parser.add_argument("--db", default=None, help="Optional explicit SQLite path.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process/export only the first N MEGNet records (smoke test).")
    parser.add_argument("--skip-export", action="store_true",
                        help="Do not export merged JSON; useful for smoke tests.")
    parser.add_argument("--commit-every", type=int, default=250)
    parser.add_argument("--ltol", type=float, default=0.2)
    parser.add_argument("--stol", type=float, default=0.3)
    parser.add_argument("--angle-tol", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    megnet_path = Path(args.megnet).resolve()
    robocrys_path = Path(args.robocrys).resolve()
    output_path = Path(args.output).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db).resolve() if args.db else work_dir / "megnet_robocrys.sqlite"

    if not megnet_path.exists():
        raise FileNotFoundError(megnet_path)
    if not robocrys_path.exists():
        raise FileNotFoundError(robocrys_path)
    if args.commit_every <= 0:
        raise ValueError("--commit-every must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")

    logging.info("=" * 78)
    logging.info("MEGNet <-> ROBOCRYS STRUCTURE ALIGNMENT")
    logging.info("Script version: %s", SCRIPT_VERSION)
    logging.info("MEGNet: %s", megnet_path)
    logging.info("Robocrys: %s", robocrys_path)
    logging.info("Output: %s", output_path)
    logging.info("SQLite: %s", db_path)
    logging.info("Computing SHA256 fingerprints...")
    megnet_sha = sha256_file(megnet_path)
    robocrys_sha = sha256_file(robocrys_path)
    logging.info("MEGNet SHA256: %s", megnet_sha)
    logging.info("Robocrys SHA256: %s", robocrys_sha)

    conn = init_db(db_path, megnet_sha, robocrys_sha)
    try:
        build_robocrys_index(conn, robocrys_path, args.commit_every)
        matcher = make_matcher(args)
        process_megnet(
            conn, megnet_path, matcher, args.commit_every, args.limit
        )

        if not args.skip_export:
            export_outputs(
                conn, megnet_path, output_path, work_dir, args.limit, args
            )

        counts = dict(
            conn.execute(
                "SELECT status, COUNT(*) FROM mp_results GROUP BY status"
            ).fetchall()
        )
        logging.info("Final SQLite result counts: %s", counts)
        logging.info("Alignment task finished.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
