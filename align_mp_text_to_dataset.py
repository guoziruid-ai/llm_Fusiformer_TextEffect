#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Align Robocrys descriptions to an MP2018.6.1 master dataset.

Priority:
  1) exact material ID;
  2) exact structure fingerprint (fast path);
  3) pymatgen StructureMatcher within the same reduced composition.

The base dataset is preserved: only description and _text_alignment are added.
Input files are expected to be top-level JSON arrays by default.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import time
from collections import Counter
from decimal import Decimal
from functools import reduce
from math import gcd
from pathlib import Path


class SafeJSONReader:
    """Replace NaN/Infinity tokens outside strings while streaming JSON."""

    TOKENS = (b"-Infinity", b"Infinity", b"NaN")
    LEFT = set(b" \t\r\n:,[{")
    RIGHT = set(b" \t\r\n,]}")

    def __init__(self, fp, chunk_size=1024 * 1024):
        self.fp = fp
        self.chunk_size = chunk_size
        self.pending = b""
        self.buffer = bytearray()
        self.eof = False
        self.in_string = False
        self.escaped = False
        self.prev = None

    def _process(self, data, limit, eof=False):
        out = bytearray()
        i = 0
        while i < limit:
            c = data[i]

            if self.in_string:
                out.append(c)
                if self.escaped:
                    self.escaped = False
                elif c == 92:
                    self.escaped = True
                elif c == 34:
                    self.in_string = False
                self.prev = c
                i += 1
                continue

            if c == 34:
                out.append(c)
                self.in_string = True
                self.escaped = False
                self.prev = c
                i += 1
                continue

            replaced = False
            if self.prev is None or self.prev in self.LEFT:
                for token in self.TOKENS:
                    if data.startswith(token, i):
                        j = i + len(token)
                        if j < len(data):
                            right_ok = data[j] in self.RIGHT
                        else:
                            right_ok = eof
                        if right_ok:
                            out.extend(b"null")
                            self.prev = ord("l")
                            i = j
                            replaced = True
                            break
            if replaced:
                continue

            out.append(c)
            self.prev = c
            i += 1

        return bytes(out), i

    def _fill(self):
        raw = self.fp.read(self.chunk_size)
        if raw:
            data = self.pending + raw
            limit = max(0, len(data) - 16)
            if limit:
                processed, consumed = self._process(data, limit, eof=False)
                self.buffer.extend(processed)
                self.pending = data[consumed:]
            else:
                self.pending = data
        else:
            self.eof = True
            if self.pending:
                processed, _ = self._process(
                    self.pending, len(self.pending), eof=True
                )
                self.buffer.extend(processed)
                self.pending = b""

    def read(self, n=-1):
        if n == 0:
            return b""
        if n is None or n < 0:
            parts = []
            while True:
                chunk = self.read(self.chunk_size)
                if not chunk:
                    break
                parts.append(chunk)
            return b"".join(parts)

        while len(self.buffer) < n and not self.eof:
            self._fill()
        result = bytes(self.buffer[:n])
        del self.buffer[:n]
        return result


def records(path, prefix="item"):
    import ijson
    with open(path, "rb") as raw:
        yield from ijson.items(SafeJSONReader(raw), prefix)


def builtin(x):
    if isinstance(x, Decimal):
        return float(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): builtin(v) for k, v in x.items()}
    if isinstance(x, list):
        return [builtin(v) for v in x]
    return x


def get_id(r, field):
    if field and field != "auto":
        v = r.get(field)
        if v is not None and str(v).strip():
            return str(v).strip()
    for k in ("mp_id", "material_id", "materialid", "id", "jid", "task_id"):
        v = r.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def get_energy(r, field):
    try:
        v = float(r.get(field))
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def get_formula(r):
    for k in ("formula", "pretty_formula", "formula_pretty",
              "chemical_formula", "reduced_formula"):
        if r.get(k):
            return str(r[k])
    return ""


def get_structure_payload(r, field):
    value = r.get(field) if field else None
    if value is None:
        value = r.get("atoms")
    if value is None:
        value = r.get("structure")
    return value


def as_structure(payload):
    if payload is None:
        return None
    from pymatgen.core import Structure

    if isinstance(payload, dict):
        if all(k in payload for k in ("lattice_mat", "coords", "elements")):
            if len(payload["coords"]) != len(payload["elements"]):
                return None
            return Structure(
                lattice=payload["lattice_mat"],
                species=payload["elements"],
                coords=payload["coords"],
                coords_are_cartesian=bool(payload.get("cartesian", False)),
                to_unit_cell=True,
                validate_proximity=False,
            )
        if "lattice" in payload and "sites" in payload:
            try:
                return Structure.from_dict(payload)
            except Exception:
                return None
    return None


def comp_key(s):
    counts = Counter()
    for site in s:
        for specie, occupancy in site.species.items():
            counts[str(specie)] += float(occupancy)
    if not counts:
        return None
    scale = 10000
    ints = [int(round(v * scale)) for v in counts.values()]
    common = reduce(gcd, ints)
    if not common:
        return None
    return "|".join(
        f"{el}:{int(round(amount * scale)) // common}"
        for el, amount in sorted(counts.items())
    )


def fingerprint(s, decimals=5):
    lattice = tuple(
        round(float(v), decimals)
        for row in s.lattice.matrix for v in row
    )
    sites = []
    for site in s:
        xyz = tuple(round(float(v) % 1.0, decimals) for v in site.frac_coords)
        sites.append((site.species_string, xyz))
    sites.sort()
    return hashlib.sha256(repr((lattice, sites)).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_index(args, db_path):
    db = sqlite3.connect(str(db_path))
    db.executescript("""
        DROP TABLE IF EXISTS txt;
        CREATE TABLE txt (
            rid INTEGER PRIMARY KEY,
            source_index INTEGER,
            source_id TEXT,
            composition TEXT,
            fingerprint TEXT,
            atoms_json TEXT,
            description TEXT,
            e_form REAL,
            formula TEXT
        );
        CREATE INDEX idx_txt_id ON txt(source_id);
        CREATE INDEX idx_txt_comp ON txt(composition);
        CREATE INDEX idx_txt_fp ON txt(fingerprint);
    """)

    batch = []
    count = missing = no_struct = 0
    start = time.time()

    for i, raw in enumerate(records(args.text_data, args.text_prefix)):
        r = builtin(raw)
        desc = r.get(args.text_field)
        if not isinstance(desc, str) or not desc.strip():
            missing += 1
            continue

        payload = get_structure_payload(r, args.text_structure_field)
        s = as_structure(payload) if payload is not None else None
        if s is None:
            no_struct += 1
            ckey = fp = None
        else:
            ckey = comp_key(s)
            fp = fingerprint(s)

        atoms_json = (
            json.dumps(builtin(payload), ensure_ascii=False, separators=(",", ":"))
            if payload is not None else None
        )
        batch.append((
            i, get_id(r, args.text_id_field), ckey, fp, atoms_json,
            desc.strip(), get_energy(r, args.target_field), get_formula(r)
        ))

        if len(batch) >= 500:
            db.executemany("""
                INSERT INTO txt
                (source_index, source_id, composition, fingerprint,
                 atoms_json, description, e_form, formula)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, batch)
            db.commit()
            count += len(batch)
            batch.clear()
            if count % 5000 == 0:
                print(f"[INDEX] {count:,} text records indexed", flush=True)

    if batch:
        db.executemany("""
            INSERT INTO txt
            (source_index, source_id, composition, fingerprint,
             atoms_json, description, e_form, formula)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, batch)
        db.commit()
        count += len(batch)

    print(
        f"[INDEX DONE] indexed={count:,}, missing_text={missing:,}, "
        f"no_structure={no_struct:,}, time={time.time()-start:.1f}s",
        flush=True
    )
    return db


def make_matcher(args):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    return StructureMatcher(
        ltol=args.ltol,
        stol=args.stol,
        angle_tol=args.angle_tol,
        primitive_cell=False,
        scale=True,
        attempt_supercell=False,
    )


def match_one(db, r, args, matcher, used):
    base_id = get_id(r, args.base_id_field)

    # First priority: exact ID.
    if base_id:
        rows = db.execute("""
            SELECT rid, source_index, source_id, description, e_form
            FROM txt WHERE source_id=?
        """, (base_id,)).fetchall()
        if len(rows) == 1:
            if rows[0][0] in used:
                return None, None, "text_record_already_used"
            return rows[0], "exact_id", "matched"
        if len(rows) > 1:
            return None, None, "duplicate_text_id_ambiguous"

    if args.id_only:
        return None, None, "no_exact_id_match"

    payload = get_structure_payload(r, args.base_structure_field)
    base_s = as_structure(payload) if payload is not None else None
    if base_s is None:
        return None, None, "no_id_match_and_no_base_structure"

    # Fast path: same lattice basis, site positions and atom ordering-independent
    # fingerprint.
    fp = fingerprint(base_s)
    rows = db.execute("""
        SELECT rid, source_index, source_id, description, e_form
        FROM txt WHERE fingerprint=?
    """, (fp,)).fetchall()
    rows = [x for x in rows if x[0] not in used]
    if len(rows) == 1:
        return rows[0], "exact_structure_fingerprint", "matched"
    if len(rows) > 1:
        return None, None, "duplicate_structure_fingerprint_ambiguous"

    # Robust fallback: only compare structures with the same reduced composition.
    ckey = comp_key(base_s)
    if not ckey:
        return None, None, "cannot_extract_composition"

    candidates = db.execute("""
        SELECT rid, source_index, source_id, atoms_json, description, e_form
        FROM txt WHERE composition=?
    """, (ckey,)).fetchall()
    candidates = [x for x in candidates if x[0] not in used]

    if not candidates:
        return None, None, "no_same_composition_candidate"
    if len(candidates) > args.max_candidates:
        return None, None, f"too_many_candidates_{len(candidates)}"

    hits = []
    for x in candidates:
        if not x[3]:
            continue
        try:
            candidate_s = as_structure(json.loads(x[3]))
            if candidate_s is not None and matcher.fit(base_s, candidate_s):
                hits.append(x)
                if len(hits) > 1:
                    break
        except Exception:
            continue

    if len(hits) == 1:
        x = hits[0]
        return (x[0], x[1], x[2], x[4], x[5]), \
            "pymatgen_structure_match", "matched"
    if len(hits) > 1:
        return None, None, "ambiguous_structure_match"
    return None, None, "structure_not_matched"


def main():
    p = argparse.ArgumentParser(
        description="Align Robocrys text into an MP2018.6.1 master dataset."
    )
    p.add_argument("--base-data", required=True,
                   help="MP2018.6.1 master JSON, preferably with crystal structures.")
    p.add_argument("--text-data", required=True,
                   help="Robocrys JSON containing description and structures.")
    p.add_argument("--output", required=True)
    p.add_argument("--base-prefix", default="item")
    p.add_argument("--text-prefix", default="item")
    p.add_argument("--base-id-field", default="auto")
    p.add_argument("--text-id-field", default="auto")
    p.add_argument("--base-structure-field", default="atoms")
    p.add_argument("--text-structure-field", default="atoms")
    p.add_argument("--text-field", default="description")
    p.add_argument("--output-text-field", default="description")
    p.add_argument("--target-field", default="e_form")
    p.add_argument("--ltol", type=float, default=0.2)
    p.add_argument("--stol", type=float, default=0.3)
    p.add_argument("--angle-tol", type=float, default=5.0)
    p.add_argument("--max-candidates", type=int, default=500)
    p.add_argument("--id-only", action="store_true",
                   help="Disable structure matching; only exact IDs are used.")
    p.add_argument("--keep-unmatched-description", action="store_true")
    p.add_argument("--keep-index-db", action="store_true")
    args = p.parse_args()

    base = Path(args.base_data)
    text = Path(args.text_data)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not base.is_file() or not text.is_file():
        p.error("Both --base-data and --text-data must exist.")
    if base.resolve() == output.resolve():
        p.error("Output must not overwrite the base dataset.")

    audit = output.with_name(output.stem + "_alignment_audit.csv")
    manifest = output.with_name(output.stem + "_alignment_manifest.json")
    db_path = output.with_name("." + output.name + ".text_index.sqlite")
    tmp = output.with_suffix(output.suffix + ".tmp")

    print("=" * 76)
    print("MP2018.6.1 + ROBOCRYS TEXT ALIGNMENT")
    print("Base :", base)
    print("Text :", text)
    print("Out  :", output)
    print("=" * 76)

    db = build_index(args, db_path)
    matcher = None if args.id_only else make_matcher(args)

    total = matched = 0
    used = set()
    statuses = Counter()
    start = time.time()

    with open(tmp, "w", encoding="utf-8") as out, \
         open(audit, "w", newline="", encoding="utf-8") as af:
        writer = csv.DictWriter(af, fieldnames=[
            "base_index", "base_id", "formula", "status", "method",
            "text_source_index", "text_source_id", "base_e_form",
            "text_e_form", "abs_e_form_diff", "description_chars"
        ])
        writer.writeheader()
        out.write("[\n")
        first = True

        for i, raw in enumerate(records(base, args.base_prefix)):
            r = builtin(raw)
            row, method, status = match_one(db, r, args, matcher, used)

            base_id = get_id(r, args.base_id_field) or ""
            formula = get_formula(r)
            base_e = get_energy(r, args.target_field)
            text_index = text_id = ""
            text_e = None
            diff = ""
            chars = 0

            if row is not None:
                rid, text_index, text_id, description, text_e = row
                used.add(rid)
                r[args.output_text_field] = description
                chars = len(description)
                if base_e is not None and text_e is not None:
                    diff = abs(base_e - text_e)
                r["_text_alignment"] = {
                    "status": "matched",
                    "method": method,
                    "text_source_index": text_index,
                    "text_source_id": text_id,
                    "abs_e_form_difference": diff if diff != "" else None,
                }
                matched += 1
            else:
                if not args.keep_unmatched_description:
                    r[args.output_text_field] = None
                r["_text_alignment"] = {
                    "status": status,
                    "method": None,
                }

            statuses[status] += 1
            writer.writerow({
                "base_index": i,
                "base_id": base_id,
                "formula": formula,
                "status": status,
                "method": method or "",
                "text_source_index": text_index,
                "text_source_id": text_id or "",
                "base_e_form": base_e if base_e is not None else "",
                "text_e_form": text_e if text_e is not None else "",
                "abs_e_form_diff": diff,
                "description_chars": chars,
            })

            if not first:
                out.write(",\n")
            json.dump(r, out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            first = False
            total += 1

            if total % 2000 == 0:
                out.flush()
                af.flush()
                print(
                    f"[MERGE] processed={total:,}, matched={matched:,}, "
                    f"rate={matched/total*100:.2f}%",
                    flush=True
                )

        out.write("\n]\n")

    db.close()
    os.replace(tmp, output)

    result = {
        "base_data": str(base),
        "text_data": str(text),
        "output": str(output),
        "base_sha256": sha256(base),
        "text_sha256": sha256(text),
        "output_sha256": sha256(output),
        "base_records": total,
        "matched_records": matched,
        "unmatched_records": total - matched,
        "match_rate": matched / max(total, 1),
        "status_counts": dict(statuses),
        "matching_order": ["exact_id", "exact_structure_fingerprint",
                           "pymatgen_structure_match"] if not args.id_only else ["exact_id"],
        "structure_matcher": {
            "ltol": args.ltol, "stol": args.stol,
            "angle_tol": args.angle_tol
        },
        "audit_csv": str(audit),
        "wall_time_seconds": time.time() - start,
    }
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if not args.keep_index_db and db_path.exists():
        db_path.unlink()

    print("\n" + "=" * 76)
    print("ALIGNMENT FINISHED")
    print(f"Base records : {total:,}")
    print(f"Matched      : {matched:,}")
    print(f"Unmatched    : {total-matched:,}")
    print(f"Match rate   : {matched/max(total,1)*100:.4f}%")
    for k, v in statuses.items():
        print(f"{k}: {v:,}")
    print("Merged JSON  :", output)
    print("Audit CSV    :", audit)
    print("Manifest     :", manifest)
    print(f"Wall time    : {time.time()-start:.1f}s")
    print("=" * 76)


if __name__ == "__main__":
    main()
