#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast, resumable MP2018.6.1 <-> Robocrys structure alignment (V2).

V2 preserves V1 matching semantics and SQLite schema while improving runtime:
- multiprocessing workers perform CIF parsing and StructureMatcher comparisons;
- one parent process is the only SQLite writer;
- each worker opens a read-only SQLite connection;
- worker-local bounded LRU caches avoid repeatedly parsing Robocrys atoms;
- existing mp_alignment rows are skipped by row_index for safe resume.

IMPORTANT:
- This script deliberately does NOT build/rebuild the Robocrys index.
- It requires an existing V1-compatible SQLite database with the robocrys table.
- It refuses to reset results or rebuild indexes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import sqlite3
import sys
import time
from collections import OrderedDict
from contextlib import ExitStack
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from urllib.parse import quote

try:
    import ijson
except ImportError as exc:
    raise SystemExit("Missing dependency: ijson. Install with: pip install ijson") from exc

try:
    from pymatgen.core import Lattice, Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
except ImportError as exc:
    raise SystemExit("Missing dependency: pymatgen. Install in your fusiformer environment.") from exc

LOGGER = logging.getLogger("mp_robocrys_alignment_v2")
SCRIPT_VERSION = "2.0.0"

# Worker-local state. Each spawned worker initializes its own values.
_WORKER_CONN: Optional[sqlite3.Connection] = None
_WORKER_MATCHERS: Dict[str, StructureMatcher] = {}
_WORKER_CACHE: OrderedDict = OrderedDict()
_WORKER_CACHE_STRUCTURES = 0
_WORKER_CACHE_MAX_FORMULAS = 256
_WORKER_CACHE_MAX_STRUCTURES = 512
_WORKER_CACHE_HITS = 0
_WORKER_CACHE_MISSES = 0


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
    if isinstance(value, Decimal):
        number = float(value)
        return number if math.isfinite(number) else None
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


def structure_to_atoms(structure: Structure) -> dict:
    elements = []
    for site_index, site in enumerate(structure):
        if not site.is_ordered:
            raise ValueError(f"disordered site at index {site_index}; cannot export safely")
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
    # EXACTLY the V1 thresholds and options.
    return {
        "tier1_same_cell": StructureMatcher(
            ltol=0.1, stol=0.15, angle_tol=2,
            primitive_cell=False, scale=True, attempt_supercell=False,
        ),
        "tier2_primitive": StructureMatcher(
            ltol=0.1, stol=0.15, angle_tol=2,
            primitive_cell=True, scale=True, attempt_supercell=True,
        ),
        "tier3_relaxed": StructureMatcher(
            ltol=0.2, stol=0.3, angle_tol=5,
            primitive_cell=True, scale=True, attempt_supercell=True,
        ),
    }


def rms_value(matcher: StructureMatcher, left: Structure, right: Structure) -> Optional[float]:
    try:
        result = matcher.get_rms_dist(left, right)
        if result is None:
            return None
        value = float(result[0])
        return value if math.isfinite(value) else None
    except Exception:
        return None


def worker_init(
    database_path: str,
    cache_max_formulas: int,
    cache_max_structures: int,
    energy_tolerance: float,
) -> None:
    """Open a read-only DB connection and initialize process-local matchers/cache."""
    global _WORKER_CONN, _WORKER_MATCHERS, _WORKER_CACHE
    global _WORKER_CACHE_STRUCTURES, _WORKER_CACHE_MAX_FORMULAS
    global _WORKER_CACHE_MAX_STRUCTURES, _WORKER_CACHE_HITS, _WORKER_CACHE_MISSES
    global _ENERGY_TOLERANCE

    _ENERGY_TOLERANCE = float(energy_tolerance)
    uri = "file:" + quote(str(Path(database_path).resolve()), safe="/") + "?mode=ro"
    _WORKER_CONN = sqlite3.connect(uri, uri=True, timeout=60)
    _WORKER_CONN.execute("PRAGMA query_only=ON")
    _WORKER_CONN.execute("PRAGMA busy_timeout=60000")
    _WORKER_MATCHERS = make_matchers()
    _WORKER_CACHE = OrderedDict()
    _WORKER_CACHE_STRUCTURES = 0
    _WORKER_CACHE_MAX_FORMULAS = max(1, int(cache_max_formulas))
    _WORKER_CACHE_MAX_STRUCTURES = max(1, int(cache_max_structures))
    _WORKER_CACHE_HITS = 0
    _WORKER_CACHE_MISSES = 0


def get_worker_candidates(formula: str):
    """Return cached parsed candidates for a formula, with bounded LRU memory."""
    global _WORKER_CACHE_STRUCTURES, _WORKER_CACHE_HITS, _WORKER_CACHE_MISSES

    if formula in _WORKER_CACHE:
        _WORKER_CACHE_HITS += 1
        _WORKER_CACHE.move_to_end(formula)
        return _WORKER_CACHE[formula], True

    _WORKER_CACHE_MISSES += 1
    assert _WORKER_CONN is not None
    rows = _WORKER_CONN.execute(
        "SELECT rid, mp_id, e_form, atoms_json FROM robocrys WHERE formula = ? ORDER BY rid",
        (formula,),
    ).fetchall()

    parsed = []
    parse_errors = 0
    for rid, candidate_mp_id, candidate_energy, atoms_json in rows:
        try:
            candidate_structure = atoms_to_structure(json.loads(atoms_json))
            parsed.append((int(rid), candidate_mp_id, candidate_energy, candidate_structure))
        except Exception:
            parse_errors += 1

    cache_value = (parsed, parse_errors, len(rows))
    structure_count = len(parsed)

    # Cache only if this formula fits the per-worker structure budget.
    # A single extremely common formula cannot evict the entire cache.
    if structure_count <= _WORKER_CACHE_MAX_STRUCTURES:
        while _WORKER_CACHE and (
            len(_WORKER_CACHE) >= _WORKER_CACHE_MAX_FORMULAS
            or _WORKER_CACHE_STRUCTURES + structure_count > _WORKER_CACHE_MAX_STRUCTURES
        ):
            _, evicted = _WORKER_CACHE.popitem(last=False)
            _WORKER_CACHE_STRUCTURES -= len(evicted[0])
        _WORKER_CACHE[formula] = cache_value
        _WORKER_CACHE_STRUCTURES += structure_count

    return cache_value, False


def empty_result(row_index: int, mp_id: str, mp_energy: Optional[float], status: str, error: Optional[str] = None) -> dict:
    return {
        "row_index": row_index,
        "mp_id": mp_id,
        "formula": None,
        "mp_e_form": mp_energy,
        "status": status,
        "tier": None,
        "candidate_formula_count": 0,
        "matched_candidate_count": 0,
        "selected_rid": None,
        "rms": None,
        "robocrys_e_form": None,
        "energy_abs_diff": None,
        "energy_consistent": None,
        "matched_candidates_json": "[]",
        "error": error,
        "_cache_hit": False,
    }


def worker_match(task: tuple) -> dict:
    """Match one MP record. Task contains only the fields needed by matching."""
    row_index, mp_id, mp_energy_raw, cif = task
    mp_id = str(mp_id or "")
    mp_energy = safe_float(mp_energy_raw)

    if not mp_id:
        return empty_result(row_index, mp_id, mp_energy, "missing_id", "MP record has no material_id")
    if mp_energy is None:
        return empty_result(
            row_index, mp_id, None, "invalid_target",
            "formation_energy_per_atom missing or non-finite",
        )

    try:
        if not isinstance(cif, str) or not cif.strip():
            raise ValueError("structure CIF is missing or empty")
        mp_structure = Structure.from_str(cif, fmt="cif")
        formula = mp_structure.composition.reduced_formula
    except Exception as exc:
        result = empty_result(row_index, mp_id, mp_energy, "mp_structure_parse_error", repr(exc))
        return result

    (candidates, candidate_parse_errors, raw_candidate_count), cache_hit = get_worker_candidates(formula)
    if raw_candidate_count == 0:
        result = empty_result(row_index, mp_id, mp_energy, "unmatched_formula")
        result["formula"] = formula
        result["_cache_hit"] = cache_hit
        result["_cache_lookup"] = True
        return result

    tier_matches = {
        "tier1_same_cell": [],
        "tier2_primitive": [],
        "tier3_relaxed": [],
    }
    for rid, candidate_mp_id, candidate_energy, candidate_structure in candidates:
        for tier_name in ("tier1_same_cell", "tier2_primitive", "tier3_relaxed"):
            matcher = _WORKER_MATCHERS[tier_name]
            try:
                if matcher.fit(mp_structure, candidate_structure):
                    tier_matches[tier_name].append({
                        "rid": rid,
                        "robocrys_mp_id": candidate_mp_id,
                        "robocrys_e_form": candidate_energy,
                        "rms": rms_value(matcher, mp_structure, candidate_structure),
                    })
                    break
            except Exception:
                continue

    selected_tier = None
    selected_matches = []
    for tier_name in ("tier1_same_cell", "tier2_primitive", "tier3_relaxed"):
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

    if len(selected_matches) == 1:
        selected = selected_matches[0]
        selected_rid = selected["rid"]
        selected_rms = selected["rms"]
        selected_energy = safe_float(selected["robocrys_e_form"])
        if selected_energy is not None:
            energy_diff = abs(mp_energy - selected_energy)
            energy_consistent = int(energy_diff <= _ENERGY_TOLERANCE)

    candidate_payload = []
    for item in selected_matches:
        candidate_energy = safe_float(item["robocrys_e_form"])
        diff = abs(mp_energy - candidate_energy) if candidate_energy is not None else None
        candidate_payload.append({
            "robocrys_mp_id": item["robocrys_mp_id"],
            "robocrys_e_form": candidate_energy,
            "rms": item["rms"],
            "energy_abs_diff": diff,
            "energy_consistent": bool(diff <= _ENERGY_TOLERANCE) if diff is not None else None,
        })

    error = (
        f"{candidate_parse_errors} candidate structure(s) failed to parse"
        if candidate_parse_errors else None
    )
    return {
        "row_index": row_index,
        "mp_id": mp_id,
        "formula": formula,
        "mp_e_form": mp_energy,
        "status": status,
        "tier": selected_tier,
        "candidate_formula_count": raw_candidate_count,
        "matched_candidate_count": len(selected_matches),
        "selected_rid": selected_rid,
        "rms": selected_rms,
        "robocrys_e_form": selected_energy,
        "energy_abs_diff": energy_diff,
        "energy_consistent": energy_consistent,
        "matched_candidates_json": json.dumps(candidate_payload, ensure_ascii=False, separators=(",", ":")),
        "error": error,
        "_cache_hit": cache_hit,
        "_cache_lookup": True,
    }


# Set in each worker before tasks are processed. A module global avoids putting
# the audit tolerance into every task tuple.
_ENERGY_TOLERANCE = 1e-5


def save_alignment_result(conn: sqlite3.Connection, result: dict) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO mp_alignment (
            row_index, mp_id, formula, mp_e_form, status, tier,
            candidate_formula_count, matched_candidate_count,
            selected_rid, rms, robocrys_e_form, energy_abs_diff,
            energy_consistent, matched_candidates_json, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            result["row_index"], result["mp_id"], result["formula"], result["mp_e_form"],
            result["status"], result["tier"], result["candidate_formula_count"],
            result["matched_candidate_count"], result["selected_rid"], result["rms"],
            result["robocrys_e_form"], result["energy_abs_diff"], result["energy_consistent"],
            result["matched_candidates_json"], result["error"],
        ),
    )


def iter_new_tasks(mp_path: Path, existing_rows: set, start_row: int, max_new_records: int):
    yielded = 0
    for row_index, record in enumerate(iter_json_array(mp_path)):
        if row_index < start_row:
            continue
        if row_index in existing_rows:
            continue
        yield (
            row_index,
            record.get("material_id"),
            record.get("formation_energy_per_atom"),
            record.get("structure"),
        )
        yielded += 1
        if max_new_records > 0 and yielded >= max_new_records:
            break


def status_counts(conn: sqlite3.Connection) -> dict:
    return dict(conn.execute("SELECT status, COUNT(*) FROM mp_alignment GROUP BY status").fetchall())


def run_matching(
    conn: sqlite3.Connection,
    mp_path: Path,
    database_path: Path,
    workers: int,
    energy_tolerance: float,
    commit_every: int,
    log_every: int,
    start_row: int,
    max_new_records: int,
    cache_max_formulas: int,
    cache_max_structures: int,
) -> dict:
    global _ENERGY_TOLERANCE
    _ENERGY_TOLERANCE = energy_tolerance

    existing_rows = {int(row[0]) for row in conn.execute("SELECT row_index FROM mp_alignment")}
    LOGGER.info("Existing alignment rows to resume: %s", f"{len(existing_rows):,}")
    LOGGER.info("Workers=%d | per-worker formula cache=%d | per-worker structure cache=%d",
                workers, cache_max_formulas, cache_max_structures)

    tasks = iter_new_tasks(mp_path, existing_rows, start_row, max_new_records)
    started = time.perf_counter()
    processed = 0
    pending = 0
    cache_hits = 0
    cache_misses = 0

    def consume_results(result_iter):
        nonlocal processed, pending, cache_hits, cache_misses
        for result in result_iter:
            cache_hit = bool(result.pop("_cache_hit", False))
            cache_lookup = bool(result.pop("_cache_lookup", False))
            save_alignment_result(conn, result)
            processed += 1
            pending += 1
            if cache_lookup:
                if cache_hit:
                    cache_hits += 1
                else:
                    cache_misses += 1
            if pending >= commit_every:
                conn.commit()
                pending = 0
            if processed % log_every == 0:
                if pending:
                    conn.commit()
                    pending = 0
                counts = status_counts(conn)
                elapsed = max(time.perf_counter() - started, 1e-9)
                rate = processed / elapsed
                LOGGER.info(
                    "V2 progress: new=%s resumed_existing=%s rate=%.2f records/s "
                    "unique=%s ambiguous=%s relaxed=%s unmatched=%s cache_hit=%s/%s (%.1f%%)",
                    f"{processed:,}", f"{len(existing_rows):,}", rate,
                    f"{counts.get('unique_match', 0):,}",
                    f"{counts.get('ambiguous', 0):,}",
                    f"{counts.get('relaxed_review', 0):,}",
                    f"{counts.get('unmatched_formula', 0) + counts.get('unmatched_structure', 0):,}",
                    f"{cache_hits:,}", f"{cache_hits + cache_misses:,}",
                    100.0 * cache_hits / max(cache_hits + cache_misses, 1),
                )

    if workers == 1:
        worker_init(str(database_path), cache_max_formulas, cache_max_structures, energy_tolerance)
        try:
            consume_results(map(worker_match, tasks))
        finally:
            if _WORKER_CONN is not None:
                _WORKER_CONN.close()
    else:
        context = mp.get_context("spawn")
        with context.Pool(
            processes=workers,
            initializer=worker_init,
            initargs=(str(database_path), cache_max_formulas, cache_max_structures, energy_tolerance),
        ) as pool:
            consume_results(pool.imap_unordered(worker_match, tasks, chunksize=1))

    conn.commit()
    elapsed = time.perf_counter() - started
    LOGGER.info(
        "Matching finished: newly_processed=%s elapsed=%.1fs rate=%.2f records/s cache_hit=%s/%s (%.1f%%)",
        f"{processed:,}", elapsed, processed / max(elapsed, 1e-9),
        f"{cache_hits:,}", f"{cache_hits + cache_misses:,}",
        100.0 * cache_hits / max(cache_hits + cache_misses, 1),
    )
    return {
        "newly_processed": processed,
        "elapsed_seconds": elapsed,
        "records_per_second": processed / max(elapsed, 1e-9),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_rate": cache_hits / max(cache_hits + cache_misses, 1),
        "workers": workers,
    }


AUDIT_FIELDS = [
    "row_index", "mp_id", "formula", "mp_e_form", "status", "tier",
    "candidate_formula_count", "matched_candidate_count", "selected_robocrys_mp_id",
    "rms", "robocrys_e_form", "energy_abs_diff", "energy_consistent",
    "matched_candidates_json", "error",
]


def audit_row(row: tuple) -> dict:
    (row_index, mp_id, formula, mp_e_form, status, tier, candidate_formula_count,
     matched_candidate_count, selected_robocrys_mp_id, rms, robocrys_e_form,
     energy_abs_diff, energy_consistent, matched_candidates_json, error) = row
    return {
        "row_index": row_index,
        "mp_id": mp_id or "",
        "formula": formula or "",
        "mp_e_form": mp_e_form,
        "status": status,
        "tier": tier or "",
        "candidate_formula_count": candidate_formula_count,
        "matched_candidate_count": matched_candidate_count,
        "selected_robocrys_mp_id": selected_robocrys_mp_id or "",
        "rms": rms,
        "robocrys_e_form": robocrys_e_form,
        "energy_abs_diff": energy_abs_diff,
        "energy_consistent": "" if energy_consistent is None else bool(energy_consistent),
        "matched_candidates_json": matched_candidates_json or "[]",
        "error": error or "",
    }


def write_audit_files(conn: sqlite3.Connection, audit_dir: Path) -> dict:
    audit_dir.mkdir(parents=True, exist_ok=True)
    query = """SELECT a.row_index, a.mp_id, a.formula, a.mp_e_form, a.status, a.tier,
                      a.candidate_formula_count, a.matched_candidate_count,
                      r.mp_id, a.rms, a.robocrys_e_form, a.energy_abs_diff,
                      a.energy_consistent, a.matched_candidates_json, a.error
               FROM mp_alignment a LEFT JOIN robocrys r ON r.rid = a.selected_rid
               ORDER BY a.row_index"""

    filenames = {
        "all": "alignment_audit.csv",
        "unique": "unique_matches.csv",
        "ambiguous": "ambiguous_matches.csv",
        "relaxed": "relaxed_review.csv",
        "unmatched": "unmatched_records.csv",
        "errors": "parse_errors.csv",
    }
    counts = {"audit_records": 0, "unique_matches": 0, "ambiguous_matches": 0,
              "relaxed_review": 0, "unmatched_records": 0, "parse_errors": 0,
              "candidate_rows": 0}
    candidate_fields = [
        "row_index", "mp_id", "formula", "status", "tier", "robocrys_mp_id",
        "robocrys_e_form", "rms", "energy_abs_diff", "energy_consistent",
    ]

    with ExitStack() as stack:
        handles = {}
        writers = {}
        for key, filename in filenames.items():
            handle = stack.enter_context((audit_dir / filename).open("w", newline="", encoding="utf-8-sig"))
            handles[key] = handle
            writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writers[key] = writer
        candidate_handle = stack.enter_context((audit_dir / "candidate_matches.csv").open(
            "w", newline="", encoding="utf-8-sig"))
        candidate_writer = csv.DictWriter(candidate_handle, fieldnames=candidate_fields)
        candidate_writer.writeheader()

        for raw in conn.execute(query):
            row = audit_row(raw)
            counts["audit_records"] += 1
            writers["all"].writerow(row)
            status = row["status"]
            if status == "unique_match":
                writers["unique"].writerow(row)
                counts["unique_matches"] += 1
            elif status == "ambiguous":
                writers["ambiguous"].writerow(row)
                counts["ambiguous_matches"] += 1
            elif status == "relaxed_review":
                writers["relaxed"].writerow(row)
                counts["relaxed_review"] += 1
            elif str(status).startswith("unmatched"):
                writers["unmatched"].writerow(row)
                counts["unmatched_records"] += 1
            if status in {"mp_structure_parse_error", "missing_id", "invalid_target"}:
                writers["errors"].writerow(row)
                counts["parse_errors"] += 1

            try:
                candidates = json.loads(row["matched_candidates_json"])
            except Exception:
                candidates = []
            for candidate in candidates:
                candidate_writer.writerow({
                    "row_index": row["row_index"],
                    "mp_id": row["mp_id"],
                    "formula": row["formula"],
                    "status": row["status"],
                    "tier": row["tier"],
                    **candidate,
                })
                counts["candidate_rows"] += 1
    return counts


def write_aligned_dataset(
    conn: sqlite3.Connection,
    mp_path: Path,
    output_path: Path,
    include_relaxed: bool,
) -> tuple[int, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    accepted_statuses = ["unique_match"]
    if include_relaxed:
        accepted_statuses.append("relaxed_review")
    placeholders = ",".join("?" for _ in accepted_statuses)
    alignment_map = {}
    query = f"""SELECT a.row_index, a.status, a.tier, a.selected_rid, a.rms,
                       a.robocrys_e_form, a.energy_abs_diff, a.energy_consistent,
                       a.matched_candidate_count, a.formula,
                       r.mp_id, r.e_form, r.description
                FROM mp_alignment a LEFT JOIN robocrys r ON r.rid = a.selected_rid
                WHERE a.status IN ({placeholders})
                ORDER BY a.row_index"""
    for row in conn.execute(query, accepted_statuses):
        (row_index, status, tier, selected_rid, rms, robocrys_e_form,
         energy_abs_diff, energy_consistent, matched_candidate_count, formula,
         robocrys_mp_id, robocrys_energy, description) = row
        if selected_rid is None or not description:
            continue
        if status == "relaxed_review" and matched_candidate_count != 1:
            continue
        alignment_map[int(row_index)] = {
            "status": status, "tier": tier, "selected_rid": selected_rid,
            "rms": rms, "robocrys_e_form": robocrys_e_form,
            "energy_abs_diff": energy_abs_diff, "energy_consistent": energy_consistent,
            "matched_candidate_count": matched_candidate_count, "formula": formula,
            "robocrys_mp_id": robocrys_mp_id, "robocrys_energy": robocrys_energy,
            "description": description,
        }

    LOGGER.info("Exporting aligned records from SQLite: eligible=%s", f"{len(alignment_map):,}")
    written = 0
    scanned = 0
    first = True
    with temp_path.open("w", encoding="utf-8") as out:
        out.write("[\n")
        for row_index, mp_record in enumerate(iter_json_array(mp_path)):
            scanned += 1
            alignment = alignment_map.get(row_index)
            if alignment is None:
                continue
            enriched = to_plain_json(mp_record)
            original_mp_id = str(mp_record.get("material_id") or "")
            mp_energy = safe_float(mp_record.get("formation_energy_per_atom"))
            enriched["mp_id"] = original_mp_id
            enriched["formula"] = alignment["formula"]
            # Target always comes from MP2018.6.1, not the Robocrys side.
            enriched["e_form"] = mp_energy
            enriched["description"] = alignment["description"]
            enriched["robocrys_mp_id"] = alignment["robocrys_mp_id"]
            enriched["robocrys_e_form"] = alignment["robocrys_energy"]
            try:
                structure = Structure.from_str(mp_record["structure"], fmt="cif")
                enriched["atoms"] = structure_to_atoms(structure)
                enriched["atoms_export_status"] = "success"
            except Exception as exc:
                enriched["atoms_export_status"] = "failed"
                enriched["atoms_export_error"] = repr(exc)
            enriched["alignment"] = {
                "status": alignment["status"],
                "tier": alignment["tier"],
                "rms": alignment["rms"],
                "energy_abs_diff_eV_per_atom": alignment["energy_abs_diff"],
                "energy_consistent": None if alignment["energy_consistent"] is None else bool(alignment["energy_consistent"]),
                "matched_candidate_count": alignment["matched_candidate_count"],
                "mp_source_id": original_mp_id,
                "robocrys_source_id": alignment["robocrys_mp_id"],
            }
            if not first:
                out.write(",\n")
            json.dump(enriched, out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            first = False
            written += 1
            if written and written % 2000 == 0:
                LOGGER.info("Aligned output progress: %s records", f"{written:,}")
        out.write("\n]\n")
    os.replace(temp_path, output_path)
    LOGGER.info("Aligned dataset written: records=%s scanned_mp=%s", f"{written:,}", f"{scanned:,}")
    return written, scanned


def validate_database(conn: sqlite3.Connection, database_path: Path, mp_sha: str, robocrys_sha: str) -> int:
    if not database_path.is_file():
        raise FileNotFoundError(
            f"Existing V1 SQLite database not found: {database_path}. "
            "V2 intentionally does not rebuild the Robocrys index."
        )
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    required = {"metadata", "robocrys", "mp_alignment"}
    missing = required - tables
    if missing:
        raise RuntimeError(f"Database is missing required V1 tables: {sorted(missing)}")
    integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
    if integrity != "ok":
        raise RuntimeError(f"SQLite quick_check failed: {integrity}")

    old_mp_sha = conn.execute("SELECT value FROM metadata WHERE key='mp_sha256'").fetchone()
    old_rob_sha = conn.execute("SELECT value FROM metadata WHERE key='robocrys_sha256'").fetchone()
    if not old_mp_sha or old_mp_sha[0] != mp_sha:
        raise RuntimeError("MP source SHA256 does not match the existing database. Refusing to resume.")
    if not old_rob_sha or old_rob_sha[0] != robocrys_sha:
        raise RuntimeError("Robocrys source SHA256 does not match the existing database. Refusing to resume.")

    robocrys_count = int(conn.execute("SELECT COUNT(*) FROM robocrys").fetchone()[0])
    if robocrys_count <= 0:
        raise RuntimeError("Robocrys index is empty; V2 expects the existing V1 index.")
    indexes = {r[1] for r in conn.execute("PRAGMA index_list('robocrys')")}
    if "idx_robocrys_formula" not in indexes:
        raise RuntimeError("Robocrys formula index idx_robocrys_formula is missing.")
    return robocrys_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimized, resumable MP2018.6.1 <-> Robocrys alignment.")
    parser.add_argument("--mp-data", default="data/mp.2018.6.1.json")
    parser.add_argument("--robocrys-data", default="data/dataset_mp2018_formation_energy_robocrys.json")
    parser.add_argument("--output", default="data/mp2018_6_1_with_robocrys.json")
    parser.add_argument("--audit-dir", default="data/alignment")
    parser.add_argument("--database", default="data/alignment/alignment_work.sqlite")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes; start with 4, then try 6-8 if RAM permits.")
    parser.add_argument("--cache-max-formulas", type=int, default=256, help="Maximum cached formulas per worker.")
    parser.add_argument("--cache-max-structures", type=int, default=512, help="Maximum cached parsed candidate structures per worker.")
    parser.add_argument("--energy-tolerance", type=float, default=1e-5)
    parser.add_argument("--commit-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--start-row", type=int, default=0, help="Only consider MP rows at or after this zero-based row index.")
    parser.add_argument("--max-new-records", type=int, default=0, help="Process at most N previously unprocessed rows; 0 means all remaining rows.")
    parser.add_argument("--include-relaxed", action="store_true", help="Include unique Tier-3 matches in final output; not recommended for primary experiments.")
    parser.add_argument("--no-export", action="store_true", help="Do not regenerate JSON/CSV/manifest after matching; useful for smoke tests.")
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
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.cache_max_formulas < 1 or args.cache_max_structures < 1:
        raise ValueError("Cache limits must be >= 1")
    if args.commit_every < 1 or args.log_every < 1:
        raise ValueError("--commit-every and --log-every must be >= 1")
    if args.start_row < 0 or args.max_new_records < 0:
        raise ValueError("--start-row and --max-new-records must be >= 0")
    if args.energy_tolerance < 0:
        raise ValueError("--energy-tolerance must be >= 0")
    if output_path in (mp_path, robocrys_path):
        raise ValueError("Output path must not overwrite an input dataset")

    LOGGER.info("=" * 78)
    LOGGER.info("MP2018.6.1 <-> ROBOCRYS ALIGNMENT V2")
    LOGGER.info("Version: %s", SCRIPT_VERSION)
    LOGGER.info("MP input: %s", mp_path)
    LOGGER.info("Robocrys input: %s", robocrys_path)
    LOGGER.info("Database: %s", database_path)
    LOGGER.info("Workers: %d", args.workers)
    LOGGER.info("=" * 78)

    LOGGER.info("Computing source SHA256 fingerprints...")
    mp_sha = sha256_file(mp_path)
    robocrys_sha = sha256_file(robocrys_path)
    LOGGER.info("MP SHA256: %s", mp_sha)
    LOGGER.info("Robocrys SHA256: %s", robocrys_sha)

    if not database_path.is_file():
        raise FileNotFoundError(
            f"Existing V1 SQLite database not found: {database_path}. "
            "V2 will not create or rebuild the index; point --database to your backed-up V1 database."
        )
    conn = sqlite3.connect(str(database_path), timeout=60)
    conn.execute("PRAGMA busy_timeout=60000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    try:
        robocrys_count = validate_database(conn, database_path, mp_sha, robocrys_sha)
        LOGGER.info("Existing Robocrys index validated: %s records", f"{robocrys_count:,}")

        run_stats = run_matching(
            conn=conn,
            mp_path=mp_path,
            database_path=database_path,
            workers=args.workers,
            energy_tolerance=args.energy_tolerance,
            commit_every=args.commit_every,
            log_every=args.log_every,
            start_row=args.start_row,
            max_new_records=args.max_new_records,
            cache_max_formulas=args.cache_max_formulas,
            cache_max_structures=args.cache_max_structures,
        )

        counts = status_counts(conn)
        total_aligned_rows = int(conn.execute("SELECT COUNT(*) FROM mp_alignment").fetchone()[0])
        LOGGER.info("Database status counts: %s", counts)
        LOGGER.info("Total aligned MP rows in database: %s", f"{total_aligned_rows:,}")

        if args.no_export:
            LOGGER.info("--no-export supplied: JSON/CSV/manifest export skipped.")
            return

        LOGGER.info("Exporting audit CSV files...")
        audit_counts = write_audit_files(conn, audit_dir)
        output_count, mp_scanned = write_aligned_dataset(
            conn, mp_path, output_path, include_relaxed=args.include_relaxed
        )
        energy_mismatch_count = int(conn.execute(
            "SELECT COUNT(*) FROM mp_alignment WHERE status='unique_match' AND energy_consistent=0"
        ).fetchone()[0])

        manifest = {
            "script_version": SCRIPT_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "mp_data": str(mp_path), "mp_sha256": mp_sha,
                "robocrys_data": str(robocrys_path), "robocrys_sha256": robocrys_sha,
            },
            "output": {
                "path": str(output_path), "records": output_count,
                "sha256": sha256_file(output_path) if output_path.exists() else None,
                "includes_relaxed": bool(args.include_relaxed),
            },
            "database": str(database_path),
            "database_alignment_rows": total_aligned_rows,
            "mp_records_scanned_during_export": mp_scanned,
            "energy_tolerance_eV_per_atom": args.energy_tolerance,
            "energy_consistency_is_audit_only": True,
            "workers": args.workers,
            "worker_cache": {
                "max_formulas_per_worker": args.cache_max_formulas,
                "max_structures_per_worker": args.cache_max_structures,
            },
            "matching_policy": {
                "tier1_same_cell": {"ltol": 0.1, "stol": 0.15, "angle_tol": 2,
                                    "primitive_cell": False, "scale": True,
                                    "attempt_supercell": False, "unique_match_auto_accepted": True},
                "tier2_primitive": {"ltol": 0.1, "stol": 0.15, "angle_tol": 2,
                                    "primitive_cell": True, "scale": True,
                                    "attempt_supercell": True, "unique_match_auto_accepted": True},
                "tier3_relaxed": {"ltol": 0.2, "stol": 0.3, "angle_tol": 5,
                                   "primitive_cell": True, "scale": True,
                                   "attempt_supercell": True,
                                   "auto_accepted": bool(args.include_relaxed)},
            },
            "run_stats": run_stats,
            "status_counts": counts,
            "energy_mismatch_unique_strict_count": energy_mismatch_count,
            "audit_counts": audit_counts,
        }
        manifest_path = audit_dir / "alignment_manifest.json"
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)

        LOGGER.info("=" * 78)
        LOGGER.info("ALIGNMENT V2 FINISHED")
        LOGGER.info("Status counts: %s", counts)
        LOGGER.info("Unique strict matches: %s", f"{counts.get('unique_match', 0):,}")
        LOGGER.info("Ambiguous: %s", f"{counts.get('ambiguous', 0):,}")
        LOGGER.info("Relaxed review: %s", f"{counts.get('relaxed_review', 0):,}")
        LOGGER.info("Unmatched formula: %s", f"{counts.get('unmatched_formula', 0):,}")
        LOGGER.info("Unmatched structure: %s", f"{counts.get('unmatched_structure', 0):,}")
        LOGGER.info("Final output records: %s", f"{output_count:,}")
        LOGGER.info("Energy mismatch among unique strict matches: %s", f"{energy_mismatch_count:,}")
        LOGGER.info("Audit directory: %s", audit_dir)
        LOGGER.info("Manifest: %s", manifest_path)
        LOGGER.info("=" * 78)
    finally:
        conn.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
