#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Second-pass MEGNet/Robocrys recovery. The first-pass SQLite DB is READ ONLY."""

import argparse, csv, json, logging, math, sqlite3, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

VERSION = "1.0.0"
STAGES = [
    ("strict_primitive", .05, .10, 2.0, False, True),
    ("standard_primitive", .20, .30, 5.0, False, True),
    ("supercell", .20, .30, 5.0, True, True),
    ("relaxed_review", .30, .50, 8.0, True, False),
]

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--megnet", default="data/megnet.json")
    p.add_argument("--original-db", default="data/alignment_megnet/megnet_robocrys.sqlite")
    p.add_argument("--output-dir", default="data/alignment_megnet/residual_v1")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="Debug: max new rows; 0=all")
    p.add_argument("--progress-every", type=int, default=250)
    p.add_argument("--commit-every", type=int, default=50)
    p.add_argument("--chunk-mb", type=int, default=8)
    return p.parse_args()

def log_init(out):
    out.mkdir(parents=True, exist_ok=True)
    log = out / "recover_unmatched_megnet.log"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(log, encoding="utf-8")], force=True)
    return log

def iter_json_array(path, chunk_mb=8):
    """Stream top-level JSON array; standard json decoder accepts NaN/Infinity."""
    dec, size = json.JSONDecoder(), max(1, chunk_mb) * 1024 * 1024
    with Path(path).open("r", encoding="utf-8-sig") as f:
        buf, pos, eof = f.read(size), 0, False
        def refill(b, p):
            nonlocal eof
            rem, more = b[p:], f.read(size)
            if not more: eof = True
            return rem + more, 0
        while True:
            while pos < len(buf) and buf[pos].isspace(): pos += 1
            if pos < len(buf): break
            buf, pos = refill(buf, pos)
            if eof and not buf: raise ValueError("Empty JSON file")
        if buf[pos] != "[": raise ValueError("Expected top-level JSON array")
        pos += 1
        while True:
            while True:
                while pos < len(buf) and (buf[pos].isspace() or buf[pos] == ","): pos += 1
                if pos < len(buf): break
                if eof: raise ValueError("Unexpected EOF before closing array")
                buf, pos = refill(buf, pos)
            if buf[pos] == "]": return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof: raise
                buf, pos = refill(buf, pos)
                continue
            if not isinstance(obj, dict): raise ValueError("Expected object records")
            yield obj
            pos = end
            if pos >= size: buf, pos = buf[pos:], 0

def composition_key(formula):
    if not formula: return None
    try:
        vals = []
        for el, amount in Composition(str(formula)).items():
            x = float(amount)
            if math.isfinite(x) and x > 0:
                vals.append((getattr(el, "symbol", str(el)), Fraction(x).limit_denominator(10000)))
        if not vals: return None
        den = reduce(lcm, (x.denominator for _, x in vals), 1)
        nums = [int(x * den) for _, x in vals]
        g = reduce(gcd, nums)
        return tuple(sorted((vals[i][0], nums[i] // g) for i in range(len(vals))))
    except Exception:
        return None

def to_structure(atoms):
    if isinstance(atoms, str): atoms = json.loads(atoms)
    if not isinstance(atoms, dict): raise TypeError("atoms is not a dict")
    lat = np.asarray(atoms["lattice_mat"], dtype=float)
    coords = np.asarray(atoms["coords"], dtype=float)
    elements = atoms["elements"]
    if lat.shape != (3, 3) or coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"bad lattice/coords shapes: {lat.shape}/{coords.shape}")
    if len(elements) != len(coords): raise ValueError("elements/coords length mismatch")
    if not np.isfinite(lat).all() or not np.isfinite(coords).all():
        raise ValueError("non-finite lattice or coordinates")
    return Structure(Lattice(lat), [str(x) for x in elements], coords,
                     coords_are_cartesian=False, to_unit_cell=True,
                     validate_proximity=False)

def open_original(path):
    c = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA query_only=ON")
    c.execute("PRAGMA busy_timeout=60000")
    return c

def get_residuals(c):
    rows = c.execute("""SELECT row_idx,megnet_id,formula_key,status,candidate_count,
                               match_count,error FROM mp_results
                        WHERE status <> 'unique_match' ORDER BY row_idx""").fetchall()
    return {int(r["row_idx"]): dict(r) for r in rows}

def make_indices(c):
    exact, comp = defaultdict(list), defaultdict(list)
    n = 0
    for r in c.execute("SELECT row_idx,formula_key FROM robocrys"):
        rid, formula = int(r["row_idx"]), r["formula_key"]
        if formula:
            exact[str(formula)].append(rid)
            key = composition_key(formula)
            if key is not None: comp[key].append(rid)
        n += 1
        if n % 10000 == 0: logging.info("Robocrys index: %d records", n)
    logging.info("Index ready: records=%d formulas=%d compositions=%d",
                 n, len(exact), len(comp))
    return exact, comp

def get_candidates(residual, rec, exact, comp):
    ids = {}
    fk = residual.get("formula_key")
    if fk:
        for rid in exact.get(str(fk), []): ids[rid] = "exact_formula"
    key = composition_key(rec.get("formula") or fk)
    if key is not None:
        for rid in comp.get(key, []):
            ids[rid] = "exact_and_composition" if rid in ids else "normalized_composition"
    return sorted(ids), ids

def fetch_candidates(c, ids, cache):
    missing = [x for x in ids if x not in cache]
    for start in range(0, len(missing), 700):
        batch = missing[start:start+700]
        marks = ",".join("?" for _ in batch)
        rows = c.execute(f"""SELECT row_idx,mp_id,formula_key,atoms_json,description,e_form,nsites
                             FROM robocrys WHERE row_idx IN ({marks})""", batch)
        for r in rows:
            d = dict(r)
            try: d["structure"], d["structure_error"] = to_structure(d["atoms_json"]), ""
            except Exception as e: d["structure"], d["structure_error"] = None, repr(e)
            cache[int(d["row_idx"])] = d
    return [cache[x] for x in ids if x in cache]

def make_matchers():
    return {
        name: StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle,
                               primitive_cell=True, scale=True,
                               attempt_supercell=supercell)
        for name, ltol, stol, angle, supercell, _ in STAGES
    }

def evaluate(me_struct, candidates, matchers):
    diag = {int(c["row_idx"]): {"metrics": {}} for c in candidates}
    valid = [c for c in candidates if c["structure"] is not None]
    if not valid: return None, "candidate_structure_parse_error", "", diag
    chosen, status, chosen_stage = None, "unmatched_after_recovery", ""
    for name, *_ in STAGES:
        found, matcher = [], matchers[name]
        for c in valid:
            try:
                result = matcher.get_rms_dist(me_struct, c["structure"])
                if result is None:
                    diag[int(c["row_idx"])]["metrics"][name] = (0, None, None)
                else:
                    rms = float(result[0]) if result[0] is not None else None
                    mx = float(result[1]) if result[1] is not None else None
                    diag[int(c["row_idx"])]["metrics"][name] = (1, rms, mx)
                    found.append((c, rms, mx))
            except Exception as e:
                diag[int(c["row_idx"])]["metrics"][name] = (0, None, None)
                diag[int(c["row_idx"])]["error"] = repr(e)
        if len(found) == 1:
            chosen, chosen_stage = found[0], name
            status = "relaxed_review" if name == "relaxed_review" else f"recovered_{name}"
            break
        if len(found) > 1: status = "ambiguous_after_recovery"
    return chosen, status, chosen_stage, diag

def finite_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError): return None

def init_output(path, resume, overwrite):
    if path.exists() and overwrite: path.unlink()
    if path.exists() and not resume:
        raise FileExistsError(f"{path} exists; use --resume or --overwrite")
    c = sqlite3.connect(path, timeout=60)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.executescript("""
    CREATE TABLE IF NOT EXISTS recovery_results(
      row_idx INTEGER PRIMARY KEY,megnet_id TEXT,original_status TEXT,formula_key TEXT,
      original_candidate_count INTEGER,retested_candidate_count INTEGER,recovery_status TEXT,
      matched_stage TEXT,robocrys_row_idx INTEGER,robocrys_id TEXT,robocrys_formula_key TEXT,
      megnet_e_form REAL,robocrys_e_form REAL,energy_abs_diff REAL,rms REAL,max_rms REAL,
      description TEXT,error TEXT);
    CREATE TABLE IF NOT EXISTS candidate_audit(
      megnet_row_idx INTEGER,megnet_id TEXT,original_status TEXT,robocrys_row_idx INTEGER,
      robocrys_id TEXT,robocrys_formula_key TEXT,candidate_source TEXT,candidate_nsites INTEGER,
      candidate_e_form REAL,energy_abs_diff REAL,
      strict_match INTEGER,strict_rms REAL,strict_max_rms REAL,
      standard_match INTEGER,standard_rms REAL,standard_max_rms REAL,
      supercell_match INTEGER,supercell_rms REAL,supercell_max_rms REAL,
      relaxed_match INTEGER,relaxed_rms REAL,relaxed_max_rms REAL,structure_error TEXT,
      PRIMARY KEY(megnet_row_idx,robocrys_row_idx));
    """)
    c.commit()
    return c

def write_rows(out, residual, rec, ids, sources, candidates, chosen, status, stage, diag, error=""):
    me = finite_float(rec.get("e_form"))
    selected = chosen[0] if chosen else None
    re = finite_float(selected.get("e_form")) if selected else None
    diff = abs(me-re) if me is not None and re is not None else None
    out.execute("INSERT OR REPLACE INTO recovery_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        residual["row_idx"], residual.get("megnet_id"), residual.get("status"),
        residual.get("formula_key"), residual.get("candidate_count") or 0, len(ids),
        status, stage, int(selected["row_idx"]) if selected else None,
        selected.get("mp_id") if selected else None,
        selected.get("formula_key") if selected else None, me, re, diff,
        chosen[1] if chosen else None, chosen[2] if chosen else None,
        selected.get("description") if selected else None, error))
    for c in candidates:
        cid = int(c["row_idx"])
        metrics = diag.get(cid, {}).get("metrics", {})
        def m(k): return metrics.get(k, (0, None, None))
        ce = finite_float(c.get("e_form"))
        ed = abs(me-ce) if me is not None and ce is not None else None
        out.execute("INSERT OR REPLACE INTO candidate_audit VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            residual["row_idx"], residual.get("megnet_id"), residual.get("status"),
            cid, c.get("mp_id"), c.get("formula_key"), sources.get(cid, "unknown"),
            c.get("nsites"), ce, ed, *m("strict_primitive"), *m("standard_primitive"),
            *m("supercell"), *m("relaxed_review"), c.get("structure_error", "")))

def export(out, outdir, manifest):
    for filename, query in [
        ("recovery_audit.csv", "SELECT * FROM recovery_results ORDER BY row_idx"),
        ("candidate_audit.csv", "SELECT * FROM candidate_audit ORDER BY megnet_row_idx,robocrys_row_idx")
    ]:
        rows = out.execute(query).fetchall()
        path = outdir / filename
        if rows:
            with path.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows([dict(r) for r in rows])
        else: path.write_text("", encoding="utf-8")
    accepted = out.execute("""SELECT * FROM recovery_results WHERE recovery_status IN
        ('recovered_strict_primitive','recovered_standard_primitive','recovered_supercell')
        ORDER BY row_idx""").fetchall()
    with (outdir / "recovered_unique_matches.jsonl").open("w", encoding="utf-8") as f:
        for r in accepted: f.write(json.dumps(dict(r), ensure_ascii=False, allow_nan=False) + "\n")
    counts = out.execute("SELECT recovery_status,COUNT(*) FROM recovery_results GROUP BY recovery_status").fetchall()
    manifest["recovery_result_counts"] = {r[0]: int(r[1]) for r in counts}
    manifest["processed_records"] = int(out.execute("SELECT COUNT(*) FROM recovery_results").fetchone()[0])
    manifest["candidate_audit_rows"] = int(out.execute("SELECT COUNT(*) FROM candidate_audit").fetchone()[0])
    manifest["accepted_unique_recoveries"] = len(accepted)
    manifest["outputs"] = {x: str((outdir/x).resolve()) for x in
        ("residual_recovery.sqlite","recovery_audit.csv","candidate_audit.csv","recovered_unique_matches.jsonl")}
    (outdir/"recovery_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    return manifest

def main():
    a = parse_args()
    megnet, original = Path(a.megnet).resolve(), Path(a.original_db).resolve()
    outdir = Path(a.output_dir).resolve()
    log = log_init(outdir)
    if not megnet.exists() or not original.exists(): raise FileNotFoundError("Input file not found")
    outdb = outdir/"residual_recovery.sqlite"
    logging.info("="*72)
    logging.info("Residual recovery v%s | MEGNet=%s", VERSION, megnet)
    logging.info("First-pass DB READ ONLY: %s", original)
    logging.info("Output directory: %s", outdir)
    src = open_original(original)
    residuals = get_residuals(src)
    orig_counts = defaultdict(int)
    for r in residuals.values(): orig_counts[r["status"]] += 1
    logging.info("Residual rows=%d; original statuses=%s", len(residuals), dict(orig_counts))
    exact, comp = make_indices(src)
    out = init_output(outdb, a.resume, a.overwrite)
    done = {int(r[0]) for r in out.execute("SELECT row_idx FROM recovery_results")}
    logging.info("Already completed=%d", len(done))
    matchers, cache = make_matchers(), {}
    start, scanned, new, seen = time.time(), 0, 0, set()
    try:
        for idx, rec in enumerate(iter_json_array(megnet, a.chunk_mb)):
            scanned += 1
            if idx not in residuals:
                if scanned % 10000 == 0: logging.info("MEGNet scanned=%d new=%d", scanned, new)
                continue
            seen.add(idx)
            if idx in done: continue
            residual = residuals[idx]
            if residual.get("megnet_id") and rec.get("id") and str(residual["megnet_id"]) != str(rec["id"]):
                logging.warning("ID mismatch row=%d SQLite=%s JSON=%s", idx, residual["megnet_id"], rec["id"])
            error = ""
            try: me_struct = to_structure(rec.get("atoms"))
            except Exception as e: me_struct, error = None, "MEGNet structure parse error: "+repr(e)
            ids, sources = get_candidates(residual, rec, exact, comp)
            cands = fetch_candidates(src, ids, cache)
            if me_struct is None: chosen,status,stage,diag = None,"megnet_structure_error","",{}
            elif not ids: chosen,status,stage,diag = None,"no_candidate_after_composition","",{}
            else: chosen,status,stage,diag = evaluate(me_struct,cands,matchers)
            write_rows(out,residual,rec,ids,sources,cands,chosen,status,stage,diag,error)
            new += 1
            if new % max(1,a.commit_every) == 0: out.commit()
            if new % max(1,a.progress_every) == 0:
                counts=dict(out.execute("SELECT recovery_status,COUNT(*) FROM recovery_results GROUP BY recovery_status").fetchall())
                logging.info("Progress scanned=%d new=%d counts=%s elapsed=%.1fs",scanned,new,counts,time.time()-start)
            if a.limit and new >= a.limit:
                logging.warning("Debug limit reached: %d rows",new)
                break
        out.commit()
    except KeyboardInterrupt:
        out.commit()
        logging.warning("Interrupted; committed current progress.")
        raise
    absent=sorted(set(residuals)-seen)
    if absent: logging.warning("Residual indices absent from JSON: %d; first=%s",len(absent),absent[:20])
    manifest={
      "script_version":VERSION,"created_utc":datetime.now(timezone.utc).isoformat(),
      "megnet_path":str(megnet),"megnet_size_bytes":megnet.stat().st_size,
      "original_db_read_only":str(original),"original_residual_counts":dict(orig_counts),
      "stages":[{"name":n,"ltol":l,"stol":s,"angle_tol":ang,"attempt_supercell":sup,"auto_accept":ok}
                for n,l,s,ang,sup,ok in STAGES],
      "policy":"Auto-accept only exactly one candidate at strict, standard or supercell stage. relaxed_review is manual review only. Energy difference is audit-only.",
      "log":str(log)}
    manifest=export(out,outdir,manifest)
    logging.info("RECOVERY FINISHED | new=%d total=%d counts=%s accepted=%d",
                 new,manifest["processed_records"],manifest["recovery_result_counts"],
                 manifest["accepted_unique_recoveries"])
    logging.info("Audit=%s",outdir/"recovery_audit.csv")
    logging.info("Candidate audit=%s",outdir/"candidate_audit.csv")
    out.close()
    src.close()

if __name__ == "__main__":
    main()
