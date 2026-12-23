#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Align MP2018.6.1 CIF structures with Robocrys descriptions.

Inputs (JSON arrays):
  1) MP2018.6.1:
       material_id, structure (CIF), formation_energy_per_atom, ...
  2) Robocrys:
       mp_id, formula, e_form, description, atoms={lattice_mat, coords, elements, ...}

Matching policy:
  Tier 1: strict same-cell match       -> auto-accept if unique
  Tier 2: strict primitive/supercell   -> auto-accept if unique
  Tier 3: relaxed match                -> review only; excluded by default
  Multiple candidates at the selected tier -> ambiguous; excluded

The energy difference is recorded as an independent audit signal. It is NOT
used to choose a structural match.

The script builds a persistent SQLite index for Robocrys records and stores
per-MP alignment results in the same database. Re-running the script resumes
from completed MP records. Use --rebuild-index or --reset-results when needed.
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
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

try:
    import ijson
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: ijson. Install with: pip install ijson"
    ) from exc

try:
    from pymatgen.core import Composition, Lattice, Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: pymatgen. Install in your fusiformer environment."
    ) from exc


LOGGER = logging.getLogger("mp_robocrys_alignment")
SCRIPT_VERSION = "1.0.0"


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def to_plain_json(value: Any) -> Any:
    """Convert ijson Decimal values recursively to JSON-serializable values."""
    if isinstance(value, Decimal):
        as_float = float(value)
        if math.isfinite(as_float):
            return as_float
        return None
    if isinstance(value, dict):
        return {str(k): to_plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def iter_json_array(path: Path) -> Iterable[dict]:
    """Stream records from a top-level JSON array."""
    with path.open("rb") as handle:
        yield from ijson.items(handle, "item")


def atoms_to_structure(atoms: dict) -> Structure:
    if not isinstance(atoms, dict):
        raise ValueError("atoms is not a dictionary")

    required = ("lattice_mat", "coords", "elements")
    missing = [key for key in required if key not in atoms]
    if missing:
        raise ValueError(f"atoms missing fields: {missing}")

    elements = atoms["elements"]
    coords = atoms["coords"]
    lattice_mat = atoms["lattice_mat"]

    if not isinstance(elements, list) or not elements:
        raise ValueError("atoms.elements is empty or not a list")
    if not isinstance(coords, list) or len(coords) != len(elements):
        raise ValueError("atoms.coords length does not match elements")
    if not isinstance(lattice_mat, list) or len(lattice_mat) != 3:
        raise ValueError("atoms.lattice_mat must be a 3x3 matrix")

    return Structure(
        Lattice(lattice_mat),
        elements,
        coords,
        coords_are_cartesian=bool(atoms.get("cartesian", False)),
        to_unit_cell=True,
    )


def atoms_formula(atoms: dict) -> str:
    elements = atoms.get("elements")
    if not isinstance(elements, list) or not elements:
        raise ValueError("No elements available for formula")
    composition = Composition(dict(Counter(elements)))
    return composition.reduced_formula


def structure_to_atoms(structure: Structure) -> dict:
    """
    Export a pymatgen Structure in the atoms schema used by the experiment
    dataset. Disordered sites are rejected rather than silently simplified.
    """
    elements = []
    for site_index, site in enumerate(structure):
        if not site.is_ordered:
            raise ValueError(
                f"disordered site at index {site_index}; "
                "cannot export one element per site safely"
            )
        elements.append(site.specie.symbol)

    lattice = structure.lattice
    return {
        "lattice_mat": lattice.matrix.tolist(),
        "coords": structure.frac_coords.tolist(),
        "elements": elements,
        "abc": list(lattice.abc),
        "angles": list(lattice.angles),
        "cartesian": False,
        "props": [""] * len(elements),
    }


def make_matchers() -> Dict[str, StructureMatcher]:
    # Tier 1: same-cell strict match.
    tier1 = StructureMatcher(
        ltol=0.1,
        stol=0.15,
        angle_tol=2,
        primitive_cell=False,
        scale=True,
        attempt_supercell=False,
    )

    # Tier 2: strict primitive-cell / supercell-equivalent match.
    tier2 = StructureMatcher(
        ltol=0.1,
        stol=0.15,
        angle_tol=2,
        primitive_cell=True,
        scale=True,
        attempt_supercell=True,
    )

    # Tier 3: relaxed fallback. Never auto-accepted by default.
    tier3 = StructureMatcher(
        ltol=0.2,
        stol=0.3,
        angle_tol=5,
        primitive_cell=True,
        scale=True,
        attempt_supercell=True,
    )

    return {
        "tier1_same_cell": tier1,
        "tier2_primitive": tier2,
        "tier3_relaxed": tier3,
    }


def get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = ?", (key,)
    ).fetchone()
    return row[0] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
        (key, str(value)),
    )


def initialize_database(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS metadata "
        "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS mp_alignment (
            row_index INTEGER PRIMARY KEY,
            mp_id TEXT,
            formula TEXT,
            mp_e_form REAL,
            status TEXT NOT NULL,
            tier TEXT,
            candidate_formula_count INTEGER DEFAULT 0,
            matched_candidate_count INTEGER DEFAULT 0,
            selected_rid INTEGER,
            rms REAL,
            robocrys_e_form REAL,
            energy_abs_diff REAL,
            energy_consistent INTEGER,
            matched_candidates_json TEXT,
            error TEXT
        )
        """
    )
    conn.commit()


def build_or_reuse_robocrys_index(
    conn: sqlite3.Connection,
    robocrys_path: Path,
    robocrys_sha: str,
    rebuild: bool,
    batch_size: int = 500,
) -> int:
    existing_sha = get_meta(conn, "robocrys_sha256")
    existing_count = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master "
        "WHERE type='table' AND name='robocrys'"
    ).fetchone()[0]

    if existing_count and not rebuild:
        if existing_sha != robocrys_sha:
            raise RuntimeError(
                "The Robocrys source file differs from the indexed file. "
                "Rebuild the index with --rebuild-index. This also clears "
                "old alignment results."
            )
        count = conn.execute("SELECT COUNT(*) FROM robocrys").fetchone()[0]
        LOGGER.info(
            "Reusing SQLite Robocrys index: %s records",
            f"{count:,}",
        )
        return int(count)

    if rebuild:
        LOGGER.warning(
            "--rebuild-index supplied: rebuilding Robocrys index and "
            "clearing previous MP alignment results."
        )
        conn.execute("DROP TABLE IF EXISTS robocrys")
        conn.execute("DELETE FROM mp_alignment")
        for key in ("robocrys_sha256", "robocrys_record_count"):
            conn.execute("DELETE FROM metadata WHERE key = ?", (key,))
        conn.commit()

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS robocrys (
            rid INTEGER PRIMARY KEY AUTOINCREMENT,
            mp_id TEXT,
            formula TEXT NOT NULL,
            e_form REAL,
            description TEXT NOT NULL,
            atoms_json TEXT NOT NULL
        )
        """
    )
    conn.commit()

    LOGGER.info("Building Robocrys SQLite index from %s", robocrys_path)
    start = time.perf_counter()
    batch = []
    inserted = 0
    skipped = 0

    for record_index, record in enumerate(iter_json_array(robocrys_path), start=1):
        try:
            atoms = record.get("atoms")
            description = record.get("description")
            if not isinstance(description, str) or not description.strip():
                skipped += 1
                continue
            if not isinstance(atoms, dict):
                skipped += 1
                continue

            formula = atoms_formula(atoms)
            atoms_json = json.dumps(
                to_plain_json(atoms),
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            batch.append(
                (
                    str(record.get("mp_id") or ""),
                    formula,
                    safe_float(record.get("e_form")),
                    description,
                    atoms_json,
                )
            )
        except Exception as exc:
            skipped += 1
            LOGGER.debug(
                "Robocrys record %d skipped: %s",
                record_index,
                exc,
            )

        if len(batch) >= batch_size:
            conn.executemany(
                """
                INSERT INTO robocrys(mp_id, formula, e_form, description, atoms_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                batch,
            )
            inserted += len(batch)
            batch.clear()
            conn.commit()

        if record_index % 5000 == 0:
            LOGGER.info(
                "Robocrys index progress: scanned=%s indexed=%s skipped=%s",
                f"{record_index:,}",
                f"{inserted + len(batch):,}",
                f"{skipped:,}",
            )

    if batch:
        conn.executemany(
            """
            INSERT INTO robocrys(mp_id, formula, e_form, description, atoms_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            batch,
        )
        inserted += len(batch)
        conn.commit()

    LOGGER.info("Creating formula index...")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_robocrys_formula "
        "ON robocrys(formula)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_robocrys_mp_id "
        "ON robocrys(mp_id)"
    )
    set_meta(conn, "robocrys_sha256", robocrys_sha)
    set_meta(conn, "robocrys_record_count", inserted)
    conn.commit()

    LOGGER.info(
        "Robocrys index ready: indexed=%s skipped=%s elapsed=%.1fs",
        f"{inserted:,}",
        f"{skipped:,}",
        time.perf_counter() - start,
    )
    return inserted


def rms_value(matcher: StructureMatcher, left: Structure, right: Structure) -> Optional[float]:
    try:
        result = matcher.get_rms_dist(left, right)
        if result is None:
            return None
        value = float(result[0])
        return value if math.isfinite(value) else None
    except Exception:
        return None


def match_mp_record(
    conn: sqlite3.Connection,
    mp_record: dict,
    row_index: int,
    matchers: Dict[str, StructureMatcher],
    energy_tolerance: float,
) -> dict:
    mp_id = str(mp_record.get("material_id") or "")
    mp_energy = safe_float(mp_record.get("formation_energy_per_atom"))

    if not mp_id:
        return {
            "row_index": row_index,
            "mp_id": mp_id,
            "formula": None,
            "mp_e_form": mp_energy,
            "status": "missing_id",
            "tier": None,
            "candidate_formula_count": 0,
            "matched_candidate_count": 0,
            "selected_rid": None,
            "rms": None,
            "robocrys_e_form": None,
            "energy_abs_diff": None,
            "energy_consistent": None,
            "matched_candidates_json": "[]",
            "error": "MP record has no material_id",
        }

    if mp_energy is None:
        return {
            "row_index": row_index,
            "mp_id": mp_id,
            "formula": None,
            "mp_e_form": None,
            "status": "invalid_target",
            "tier": None,
            "candidate_formula_count": 0,
            "matched_candidate_count": 0,
            "selected_rid": None,
            "rms": None,
            "robocrys_e_form": None,
            "energy_abs_diff": None,
            "energy_consistent": None,
            "matched_candidates_json": "[]",
            "error": "formation_energy_per_atom missing or non-finite",
        }

    try:
        cif = mp_record.get("structure")
        if not isinstance(cif, str) or not cif.strip():
            raise ValueError("structure CIF is missing or empty")
        mp_structure = Structure.from_str(cif, fmt="cif")
        formula = mp_structure.composition.reduced_formula
    except Exception as exc:
        return {
            "row_index": row_index,
            "mp_id": mp_id,
            "formula": None,
            "mp_e_form": mp_energy,
            "status": "mp_structure_parse_error",
            "tier": None,
            "candidate_formula_count": 0,
            "matched_candidate_count": 0,
            "selected_rid": None,
            "rms": None,
            "robocrys_e_form": None,
            "energy_abs_diff": None,
            "energy_consistent": None,
            "matched_candidates_json": "[]",
            "error": repr(exc),
        }

    candidates = conn.execute(
        """
        SELECT rid, mp_id, e_form, atoms_json
        FROM robocrys
        WHERE formula = ?
        """,
        (formula,),
    ).fetchall()

    if not candidates:
        return {
            "row_index": row_index,
            "mp_id": mp_id,
            "formula": formula,
            "mp_e_form": mp_energy,
            "status": "unmatched_formula",
            "tier": None,
            "candidate_formula_count": 0,
            "matched_candidate_count": 0,
            "selected_rid": None,
            "rms": None,
            "robocrys_e_form": None,
            "energy_abs_diff": None,
            "energy_consistent": None,
            "matched_candidates_json": "[]",
            "error": None,
        }

    tier_matches = {
        "tier1_same_cell": [],
        "tier2_primitive": [],
        "tier3_relaxed": [],
    }
    candidate_parse_errors = 0

    for candidate in candidates:
        rid, candidate_mp_id, candidate_energy, atoms_json = candidate

        try:
            atoms = json.loads(atoms_json)
            candidate_structure = atoms_to_structure(atoms)
        except Exception:
            candidate_parse_errors += 1
            continue

        for tier_name in (
            "tier1_same_cell",
            "tier2_primitive",
            "tier3_relaxed",
        ):
            matcher = matchers[tier_name]
            try:
                if matcher.fit(mp_structure, candidate_structure):
                    tier_matches[tier_name].append(
                        {
                            "rid": int(rid),
                            "robocrys_mp_id": candidate_mp_id,
                            "robocrys_e_form": candidate_energy,
                            "rms": rms_value(
                                matcher, mp_structure, candidate_structure
                            ),
                        }
                    )
                    break
            except Exception:
                continue

    selected_tier = None
    selected_matches = []
    for tier_name in (
        "tier1_same_cell",
        "tier2_primitive",
        "tier3_relaxed",
    ):
        if tier_matches[tier_name]:
            selected_tier = tier_name
            selected_matches = tier_matches[tier_name]
            break

    if selected_tier is None:
        status = "unmatched_structure"
    elif selected_tier == "tier3_relaxed":
        status = "relaxed_review"
    elif len(selected_matches) == 1:
        status = "unique_match"
    else:
        status = "ambiguous"

    selected_rid = None
    selected_rms = None
    selected_energy = None
    energy_diff = None
    energy_consistent = None

    # A single Tier-3 match is retained as a review candidate, but not
    # automatically included in the output unless --include-relaxed is used.
    if len(selected_matches) == 1:
        selected = selected_matches[0]
        selected_rid = selected["rid"]
        selected_rms = selected["rms"]
        selected_energy = safe_float(selected["robocrys_e_form"])
        if selected_energy is not None:
            energy_diff = abs(mp_energy - selected_energy)
            energy_consistent = int(energy_diff <= energy_tolerance)

    candidate_payload = []
    for item in selected_matches:
        candidate_energy = safe_float(item["robocrys_e_form"])
        diff = (
            abs(mp_energy - candidate_energy)
            if candidate_energy is not None
            else None
        )
        candidate_payload.append(
            {
                "robocrys_mp_id": item["robocrys_mp_id"],
                "robocrys_e_form": candidate_energy,
                "rms": item["rms"],
                "energy_abs_diff": diff,
                "energy_consistent": (
                    bool(diff <= energy_tolerance) if diff is not None else None
                ),
            }
        )

    error = (
        f"{candidate_parse_errors} candidate structure(s) failed to parse"
        if candidate_parse_errors
        else None
    )

    return {
        "row_index": row_index,
        "mp_id": mp_id,
        "formula": formula,
        "mp_e_form": mp_energy,
        "status": status,
        "tier": selected_tier,
        "candidate_formula_count": len(candidates),
        "matched_candidate_count": len(selected_matches),
        "selected_rid": selected_rid,
        "rms": selected_rms,
        "robocrys_e_form": selected_energy,
        "energy_abs_diff": energy_diff,
        "energy_consistent": energy_consistent,
        "matched_candidates_json": json.dumps(
            candidate_payload, ensure_ascii=False, separators=(",", ":")
        ),
        "error": error,
    }


def save_alignment_result(conn: sqlite3.Connection, result: dict) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO mp_alignment (
            row_index, mp_id, formula, mp_e_form, status, tier,
            candidate_formula_count, matched_candidate_count,
            selected_rid, rms, robocrys_e_form, energy_abs_diff,
            energy_consistent, matched_candidates_json, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result["row_index"],
            result["mp_id"],
            result["formula"],
            result["mp_e_form"],
            result["status"],
            result["tier"],
            result["candidate_formula_count"],
            result["matched_candidate_count"],
            result["selected_rid"],
            result["rms"],
            result["robocrys_e_form"],
            result["energy_abs_diff"],
            result["energy_consistent"],
            result["matched_candidates_json"],
            result["error"],
        ),
    )


def run_matching(
    conn: sqlite3.Connection,
    mp_path: Path,
    matchers: Dict[str, StructureMatcher],
    energy_tolerance: float,
    limit: Optional[int],
    commit_every: int = 100,
) -> None:
    total_started = time.perf_counter()
    processed = 0
    skipped_resume = 0
    pending = 0

    total_hint = "limited" if limit else "all records"
    LOGGER.info("Starting MP structure matching (%s)", total_hint)

    for row_index, record in enumerate(iter_json_array(mp_path)):
        if limit is not None and row_index >= limit:
            break

        exists = conn.execute(
            "SELECT 1 FROM mp_alignment WHERE row_index = ?",
            (row_index,),
        ).fetchone()
        if exists:
            skipped_resume += 1
            continue

        result = match_mp_record(
            conn,
            record,
            row_index,
            matchers,
            energy_tolerance,
        )
        save_alignment_result(conn, result)
        processed += 1
        pending += 1

        if pending >= commit_every:
            conn.commit()
            pending = 0

        if (row_index + 1) % 500 == 0:
            counts = dict(
                conn.execute(
                    "SELECT status, COUNT(*) FROM mp_alignment GROUP BY status"
                ).fetchall()
            )
            LOGGER.info(
                "MP progress: row=%s processed_this_run=%s resumed=%s "
                "unique=%s ambiguous=%s relaxed=%s unmatched=%s",
                f"{row_index + 1:,}",
                f"{processed:,}",
                f"{skipped_resume:,}",
                f"{counts.get('unique_match', 0):,}",
                f"{counts.get('ambiguous', 0):,}",
                f"{counts.get('relaxed_review', 0):,}",
                f"{counts.get('unmatched_formula', 0) + counts.get('unmatched_structure', 0):,}",
            )

    conn.commit()
    LOGGER.info(
        "Matching pass finished: newly_processed=%s resumed=%s elapsed=%.1fs",
        f"{processed:,}",
        f"{skipped_resume:,}",
        time.perf_counter() - total_started,
    )


AUDIT_FIELDS = [
    "row_index",
    "mp_id",
    "formula",
    "mp_e_form",
    "status",
    "tier",
    "candidate_formula_count",
    "matched_candidate_count",
    "selected_robocrys_mp_id",
    "rms",
    "robocrys_e_form",
    "energy_abs_diff",
    "energy_consistent",
    "matched_candidates_json",
    "error",
]


def alignment_row_to_dict(row: tuple, conn: sqlite3.Connection) -> dict:
    (
        row_index,
        mp_id,
        formula,
        mp_e_form,
        status,
        tier,
        candidate_formula_count,
        matched_candidate_count,
        selected_rid,
        rms,
        robocrys_e_form,
        energy_abs_diff,
        energy_consistent,
        matched_candidates_json,
        error,
    ) = row

    selected_robocrys_id = ""
    if selected_rid is not None:
        selected = conn.execute(
            "SELECT mp_id FROM robocrys WHERE rid = ?", (selected_rid,)
        ).fetchone()
        if selected:
            selected_robocrys_id = selected[0]

    return {
        "row_index": row_index,
        "mp_id": mp_id,
        "formula": formula,
        "mp_e_form": mp_e_form,
        "status": status,
        "tier": tier,
        "candidate_formula_count": candidate_formula_count,
        "matched_candidate_count": matched_candidate_count,
        "selected_robocrys_mp_id": selected_robocrys_id,
        "rms": rms,
        "robocrys_e_form": robocrys_e_form,
        "energy_abs_diff": energy_abs_diff,
        "energy_consistent": (
            "" if energy_consistent is None else bool(energy_consistent)
        ),
        "matched_candidates_json": matched_candidates_json or "[]",
        "error": error or "",
        "_selected_rid": selected_rid,
    }


def write_csv(path: Path, fields: list, rows: Iterable[dict]) -> int:
    count = 0
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def write_audit_files(conn: sqlite3.Connection, audit_dir: Path) -> dict:
    audit_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        alignment_row_to_dict(row, conn)
        for row in conn.execute(
            """
            SELECT row_index, mp_id, formula, mp_e_form, status, tier,
                   candidate_formula_count, matched_candidate_count,
                   selected_rid, rms, robocrys_e_form, energy_abs_diff,
                   energy_consistent, matched_candidates_json, error
            FROM mp_alignment
            ORDER BY row_index
            """
        )
    ]

    def export(name: str, predicate) -> int:
        selected = [row for row in rows if predicate(row)]
        return write_csv(
            audit_dir / name,
            AUDIT_FIELDS,
            selected,
        )

    counts = {
        "audit_records": len(rows),
        "unique_matches": export(
            "unique_matches.csv",
            lambda r: r["status"] == "unique_match",
        ),
        "ambiguous_matches": export(
            "ambiguous_matches.csv",
            lambda r: r["status"] == "ambiguous",
        ),
        "relaxed_review": export(
            "relaxed_review.csv",
            lambda r: r["status"] == "relaxed_review",
        ),
        "unmatched_records": export(
            "unmatched_records.csv",
            lambda r: r["status"].startswith("unmatched"),
        ),
        "parse_errors": export(
            "parse_errors.csv",
            lambda r: (
                "parse_error" in r["status"]
                or r["status"] in {"missing_id", "invalid_target"}
            ),
        ),
    }

    # Complete audit table.
    write_csv(
        audit_dir / "alignment_audit.csv",
        AUDIT_FIELDS,
        rows,
    )

    # Expand the candidate list into one row per structural candidate.
    candidate_path = audit_dir / "candidate_matches.csv"
    candidate_count = 0
    with candidate_path.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [
            "row_index",
            "mp_id",
            "formula",
            "status",
            "tier",
            "robocrys_mp_id",
            "robocrys_e_form",
            "rms",
            "energy_abs_diff",
            "energy_consistent",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            try:
                candidates = json.loads(row["matched_candidates_json"])
            except Exception:
                candidates = []
            for candidate in candidates:
                writer.writerow(
                    {
                        "row_index": row["row_index"],
                        "mp_id": row["mp_id"],
                        "formula": row["formula"],
                        "status": row["status"],
                        "tier": row["tier"],
                        **candidate,
                    }
                )
                candidate_count += 1

    counts["candidate_rows"] = candidate_count
    return counts


def write_aligned_dataset(
    conn: sqlite3.Connection,
    mp_path: Path,
    output_path: Path,
    include_relaxed: bool,
    limit: Optional[int],
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    written = 0
    started = time.perf_counter()

    LOGGER.info("Writing aligned dataset to %s", output_path)

    with temp_path.open("w", encoding="utf-8") as out:
        out.write("[\n")
        first = True

        for row_index, mp_record in enumerate(iter_json_array(mp_path)):
            if limit is not None and row_index >= limit:
                break

            alignment = conn.execute(
                """
                SELECT status, tier, selected_rid, rms, robocrys_e_form,
                       energy_abs_diff, energy_consistent,
                       matched_candidate_count, formula
                FROM mp_alignment
                WHERE row_index = ?
                """,
                (row_index,),
            ).fetchone()

            if alignment is None:
                continue

            (
                status,
                tier,
                selected_rid,
                rms,
                robocrys_e_form,
                energy_abs_diff,
                energy_consistent,
                matched_candidate_count,
                formula,
            ) = alignment

            strict_accept = status == "unique_match"
            relaxed_accept = (
                include_relaxed
                and status == "relaxed_review"
                and matched_candidate_count == 1
                and selected_rid is not None
            )
            if not (strict_accept or relaxed_accept):
                continue

            robocrys = conn.execute(
                """
                SELECT mp_id, e_form, description
                FROM robocrys
                WHERE rid = ?
                """,
                (selected_rid,),
            ).fetchone()
            if robocrys is None:
                LOGGER.warning(
                    "Missing selected Robocrys row for MP row %d",
                    row_index,
                )
                continue

            robocrys_mp_id, robocrys_energy, description = robocrys
            enriched = to_plain_json(mp_record)

            # Canonical aliases expected by the existing experiment data code.
            original_mp_id = str(mp_record.get("material_id") or "")
            mp_energy = safe_float(
                mp_record.get("formation_energy_per_atom")
            )
            enriched["mp_id"] = original_mp_id
            enriched["formula"] = formula
            enriched["e_form"] = mp_energy
            enriched["description"] = description
            enriched["robocrys_mp_id"] = robocrys_mp_id
            enriched["robocrys_e_form"] = robocrys_energy

            # Export CIF to the atoms schema used by the graph/text experiment.
            # Keep the original CIF and graph fields unchanged.
            try:
                structure = Structure.from_str(
                    mp_record["structure"],
                    fmt="cif",
                )
                enriched["atoms"] = structure_to_atoms(structure)
                enriched["atoms_export_status"] = "success"
            except Exception as exc:
                enriched["atoms_export_status"] = "failed"
                enriched["atoms_export_error"] = repr(exc)

            enriched["alignment"] = {
                "status": status,
                "tier": tier,
                "rms": rms,
                "energy_abs_diff_eV_per_atom": energy_abs_diff,
                "energy_consistent": (
                    None if energy_consistent is None else bool(energy_consistent)
                ),
                "matched_candidate_count": matched_candidate_count,
                "mp_source_id": original_mp_id,
                "robocrys_source_id": robocrys_mp_id,
            }

            if not first:
                out.write(",\n")
            json.dump(
                enriched,
                out,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            first = False
            written += 1

            if written % 1000 == 0:
                LOGGER.info(
                    "Aligned output progress: %s records",
                    f"{written:,}",
                )

        out.write("\n]\n")

    os.replace(temp_path, output_path)
    LOGGER.info(
        "Aligned dataset written: records=%s elapsed=%.1fs",
        f"{written:,}",
        time.perf_counter() - started,
    )
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align MP2018.6.1 CIF structures with Robocrys descriptions."
    )
    parser.add_argument(
        "--mp-data",
        default="data/mp.2018.6.1.json",
        help="MP2018.6.1 JSON array (default: data/mp.2018.6.1.json)",
    )
    parser.add_argument(
        "--robocrys-data",
        default="data/dataset_mp2018_formation_energy_robocrys.json",
        help="Robocrys JSON array",
    )
    parser.add_argument(
        "--output",
        default="data/mp2018_6_1_with_robocrys.json",
        help="Output JSON containing unique strict matches",
    )
    parser.add_argument(
        "--audit-dir",
        default="data/alignment",
        help="Directory for CSV audits and manifest",
    )
    parser.add_argument(
        "--database",
        default="data/alignment/alignment_work.sqlite",
        help="Persistent SQLite index/results database",
    )
    parser.add_argument(
        "--energy-tolerance",
        type=float,
        default=1e-5,
        help="Energy consistency tolerance in eV/atom (audit only)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional MP record limit for a smoke test; 0 means all",
    )
    parser.add_argument(
        "--include-relaxed",
        action="store_true",
        help="Include a single Tier-3 relaxed match in output (not recommended)",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild Robocrys SQLite index and clear prior alignment results",
    )
    parser.add_argument(
        "--reset-results",
        action="store_true",
        help="Clear prior MP alignment results but reuse the Robocrys index",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="SQLite index insert batch size",
    )
    parser.add_argument(
        "--commit-every",
        type=int,
        default=100,
        help="Commit alignment results every N MP records",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()

    mp_path = Path(args.mp_data).resolve()
    robocrys_path = Path(args.robocrys_data).resolve()
    output_path = Path(args.output).resolve()
    audit_dir = Path(args.audit_dir).resolve()
    database_path = Path(args.database).resolve()

    for path in (mp_path, robocrys_path):
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")

    if output_path in (mp_path, robocrys_path):
        raise ValueError("Output path must not overwrite either input dataset.")

    if args.energy_tolerance < 0:
        raise ValueError("--energy-tolerance must be >= 0")
    if args.limit < 0:
        raise ValueError("--limit must be >= 0")

    database_path.parent.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("=" * 78)
    LOGGER.info("MP2018.6.1 <-> ROBOCRYS ALIGNMENT")
    LOGGER.info("Script version: %s", SCRIPT_VERSION)
    LOGGER.info("MP input: %s", mp_path)
    LOGGER.info("Robocrys input: %s", robocrys_path)
    LOGGER.info("Output: %s", output_path)
    LOGGER.info("SQLite: %s", database_path)
    LOGGER.info("=" * 78)

    LOGGER.info("Computing input SHA256 fingerprints...")
    mp_sha = sha256_file(mp_path)
    robocrys_sha = sha256_file(robocrys_path)
    LOGGER.info("MP SHA256: %s", mp_sha)
    LOGGER.info("Robocrys SHA256: %s", robocrys_sha)

    conn = sqlite3.connect(str(database_path))
    try:
        initialize_database(conn)

        previous_mp_sha = get_meta(conn, "mp_sha256")
        if previous_mp_sha and previous_mp_sha != mp_sha:
            if not args.reset_results and not args.rebuild_index:
                raise RuntimeError(
                    "MP source file changed since previous run. Use "
                    "--reset-results (or --rebuild-index) to discard old "
                    "alignment results before continuing."
                )

        if args.reset_results and not args.rebuild_index:
            LOGGER.warning("Clearing previous MP alignment results.")
            conn.execute("DELETE FROM mp_alignment")
            conn.commit()

        build_or_reuse_robocrys_index(
            conn,
            robocrys_path,
            robocrys_sha,
            rebuild=args.rebuild_index,
            batch_size=args.batch_size,
        )

        set_meta(conn, "mp_sha256", mp_sha)
        conn.commit()

        limit = args.limit if args.limit > 0 else None
        matchers = make_matchers()

        run_matching(
            conn,
            mp_path,
            matchers,
            energy_tolerance=args.energy_tolerance,
            limit=limit,
            commit_every=args.commit_every,
        )

        LOGGER.info("Exporting audit CSV files...")
        audit_counts = write_audit_files(conn, audit_dir)

        output_count = write_aligned_dataset(
            conn,
            mp_path,
            output_path,
            include_relaxed=args.include_relaxed,
            limit=limit,
        )

        status_counts = dict(
            conn.execute(
                "SELECT status, COUNT(*) FROM mp_alignment GROUP BY status"
            ).fetchall()
        )

        energy_mismatch_count = conn.execute(
            """
            SELECT COUNT(*) FROM mp_alignment
            WHERE status = 'unique_match' AND energy_consistent = 0
            """
        ).fetchone()[0]

        manifest = {
            "script_version": SCRIPT_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "mp_data": str(mp_path),
                "mp_sha256": mp_sha,
                "robocrys_data": str(robocrys_path),
                "robocrys_sha256": robocrys_sha,
            },
            "output": {
                "path": str(output_path),
                "records": output_count,
                "sha256": sha256_file(output_path) if output_path.exists() else None,
                "includes_relaxed": bool(args.include_relaxed),
            },
            "database": str(database_path),
            "energy_tolerance_eV_per_atom": args.energy_tolerance,
            "energy_consistency_is_audit_only": True,
            "matching_policy": {
                "tier1_same_cell": {
                    "ltol": 0.1,
                    "stol": 0.15,
                    "angle_tol": 2,
                    "primitive_cell": False,
                    "scale": True,
                    "attempt_supercell": False,
                    "unique_match_auto_accepted": True,
                },
                "tier2_primitive": {
                    "ltol": 0.1,
                    "stol": 0.15,
                    "angle_tol": 2,
                    "primitive_cell": True,
                    "scale": True,
                    "attempt_supercell": True,
                    "unique_match_auto_accepted": True,
                },
                "tier3_relaxed": {
                    "ltol": 0.2,
                    "stol": 0.3,
                    "angle_tol": 5,
                    "primitive_cell": True,
                    "scale": True,
                    "attempt_supercell": True,
                    "auto_accepted": bool(args.include_relaxed),
                },
            },
            "limit": limit,
            "status_counts": status_counts,
            "energy_mismatch_unique_strict_count": int(energy_mismatch_count),
            "audit_counts": audit_counts,
        }

        manifest_path = audit_dir / "alignment_manifest.json"
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(
                manifest,
                handle,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        LOGGER.info("=" * 78)
        LOGGER.info("ALIGNMENT FINISHED")
        LOGGER.info("Status counts: %s", status_counts)
        LOGGER.info("Unique strict matches: %s", f"{status_counts.get('unique_match', 0):,}")
        LOGGER.info("Ambiguous: %s", f"{status_counts.get('ambiguous', 0):,}")
        LOGGER.info("Relaxed review: %s", f"{status_counts.get('relaxed_review', 0):,}")
        LOGGER.info("Unmatched formula: %s", f"{status_counts.get('unmatched_formula', 0):,}")
        LOGGER.info("Unmatched structure: %s", f"{status_counts.get('unmatched_structure', 0):,}")
        LOGGER.info("Final output records: %s", f"{output_count:,}")
        LOGGER.info("Energy mismatch among unique strict matches: %s", f"{energy_mismatch_count:,}")
        LOGGER.info("Audit directory: %s", audit_dir)
        LOGGER.info("Manifest: %s", manifest_path)
        LOGGER.info("=" * 78)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
