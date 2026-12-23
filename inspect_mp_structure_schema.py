#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inspect the JSON schema and crystal-structure fields in MP2018.6.1.

Supports:
  - top-level JSON arrays;
  - JSON objects containing a direct array (e.g. {"data": [...]});
  - top-level objects keyed by material ID;
  - non-standard NaN / Infinity constants (converted to null while reading);
  - .rar input if 7z / 7zz / unrar is installed.

This is a read-only inspection utility: it does not modify the source dataset.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path


class SafeJSONReader:
    """Streaming file wrapper that replaces NaN/Infinity outside JSON strings."""

    TOKENS = (b"-Infinity", b"Infinity", b"NaN")
    LEFT = set(b" \t\r\n:,[{")
    RIGHT = set(b" \t\r\n,]}")

    def __init__(self, fp, chunk_size=1024 * 1024):
        self.fp = fp
        self.chunk_size = chunk_size
        self.pending = b""
        self.out = bytearray()
        self.eof = False
        self.in_string = False
        self.escaped = False
        self.prev = None

    def _process(self, final=False):
        data = self.pending
        out = bytearray()
        i = 0
        # Keep a tail so a token crossing a chunk boundary is not split.
        limit = len(data) if final else max(0, len(data) - 16)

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
                            right_ok = final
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

        self.pending = data[i:]
        self.out.extend(out)

    def _fill(self):
        chunk = self.fp.read(self.chunk_size)
        if chunk:
            self.pending += chunk
            self._process(final=False)
        else:
            self.eof = True
            self._process(final=True)

    def read(self, n=-1):
        if n == 0:
            return b""
        if n is None or n < 0:
            chunks = []
            while True:
                part = self.read(self.chunk_size)
                if not part:
                    break
                chunks.append(part)
            return b"".join(chunks)

        while len(self.out) < n and not self.eof:
            self._fill()
        result = bytes(self.out[:n])
        del self.out[:n]
        return result


def open_json_reader(path):
    import ijson
    raw = open(path, "rb")
    return raw, SafeJSONReader(raw), ijson


def detect_layout(path):
    """Return (layout, prefix); layout is array, nested_array or object_map."""
    raw, reader, ijson = open_json_reader(path)
    try:
        parser = ijson.parse(reader)
        first = next(parser, None)
        if first is None:
            raise ValueError("JSON file is empty.")

        prefix, event, _ = first
        if event == "start_array" and prefix == "":
            return "array", "item"
        if event != "start_map" or prefix != "":
            raise ValueError(
                f"Unsupported JSON root: prefix={prefix!r}, event={event!r}"
            )

        # Inspect direct children only. The first direct child determines
        # whether this is {"records": [...]} or {"mp-id": {...}, ...}.
        for pfx, ev, value in parser:
            if pfx == "" and ev == "map_key":
                child_key = str(value)
                child = next(parser, None)
                if child is None:
                    break
                child_prefix, child_event, _ = child
                if child_prefix == child_key and child_event == "start_array":
                    return "nested_array", child_key + ".item"
                if child_prefix == child_key and child_event == "start_map":
                    return "object_map", ""
                # Primitive metadata: continue to next direct key.
        return "object_map", ""
    finally:
        raw.close()


def iter_records(path, layout, prefix):
    import ijson
    with open(path, "rb") as raw:
        reader = SafeJSONReader(raw)
        if layout in ("array", "nested_array"):
            yield from ijson.items(reader, prefix)
        else:
            for key, value in ijson.kvitems(reader, ""):
                if isinstance(value, dict):
                    yield value


def extract_archive(archive, output_dir):
    """Extract .rar with an available command-line extractor."""
    exe = shutil.which("7zz") or shutil.which("7z") or shutil.which("unrar")
    if exe is None:
        raise RuntimeError(
            "输入是 RAR 压缩包，但系统没有 7z/7zz/unrar。\n"
            "请先安装解压工具，例如：\n"
            "  apt-get update && apt-get install -y p7zip-full\n"
            "然后执行：\n"
            f"  7z x {archive} -o{output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if Path(exe).name.startswith("unrar"):
        cmd = [exe, "x", "-o+", str(archive), str(output_dir) + "/"]
    else:
        cmd = [exe, "x", "-y", str(archive), f"-o{output_dir}"]

    print("[RAR] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    json_files = sorted(output_dir.rglob("*.json"))
    if not json_files:
        raise RuntimeError(f"No .json file found after extraction into {output_dir}")
    if len(json_files) > 1:
        print("[RAR] Found multiple JSON files:")
        for f in json_files:
            print("  ", f)
        raise RuntimeError(
            "压缩包内有多个 JSON。请从上面选择目标文件，再用 --input 指向该 JSON。"
        )
    print("[RAR] JSON extracted:", json_files[0])
    return json_files[0]


def short_value(value, max_chars=220):
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        text = repr(value)
    if len(text) > max_chars:
        return text[:max_chars] + " ..."
    return text


def type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, (int, float, Decimal)):
        return "number"
    if isinstance(value, str):
        return "string"
    return type(value).__name__


def find_candidates(record):
    candidates = []
    names = {
        "atoms", "structure", "crystal", "crystal_structure",
        "lattice", "sites", "cif", "poscar", "structure_dict"
    }
    for key, value in record.items():
        if key.lower() in names:
            candidates.append((key, value))
    return candidates


def print_structure_detail(field, value):
    print(f"\n  [STRUCTURE CANDIDATE] {field!r}: type={type_name(value)}")
    if value is None:
        print("    value: null")
        return

    if isinstance(value, dict):
        print("    keys:", list(value.keys()))
        # JARVIS / MEGNet atoms schema.
        if "lattice_mat" in value:
            lattice = value.get("lattice_mat")
            print("    schema: atoms/lattice_mat + coords + elements")
            print("    lattice_mat:", short_value(lattice, 300))
        if "coords" in value:
            coords = value.get("coords")
            print("    coords type:", type_name(coords),
                  "| n_sites:", len(coords) if isinstance(coords, list) else "N/A")
            if isinstance(coords, list) and coords:
                print("    coords[0:2]:", short_value(coords[:2]))
        if "elements" in value:
            elements = value.get("elements")
            print("    elements type:", type_name(elements),
                  "| n_elements:", len(elements) if isinstance(elements, list) else "N/A")
            if isinstance(elements, list):
                print("    elements[0:20]:", short_value(elements[:20]))
        for k in ("abc", "angles", "cartesian", "props"):
            if k in value:
                print(f"    {k}:", short_value(value[k], 180))

        # Pymatgen-style structure dictionary.
        if "lattice" in value:
            lattice = value["lattice"]
            print("    lattice schema:", short_value(lattice, 350))
        if "sites" in value:
            sites = value["sites"]
            print("    sites type:", type_name(sites),
                  "| n_sites:", len(sites) if isinstance(sites, list) else "N/A")
            if isinstance(sites, list) and sites:
                print("    sites[0]:", short_value(sites[0], 350))

    elif isinstance(value, list):
        print("    length:", len(value))
        if value:
            print("    first item:", short_value(value[0], 350))
    elif isinstance(value, str):
        print("    string length:", len(value))
        print("    preview:", value[:300].replace("\n", "\\n"))


def inspect(args):
    source = Path(args.input)
    if not source.exists():
        raise FileNotFoundError(source)

    if source.suffix.lower() == ".rar":
        source = extract_archive(source, Path(args.extract_dir))

    if source.suffix.lower() not in (".json", ".jsn"):
        raise ValueError(
            f"当前输入不是 JSON 文件：{source}\n"
            "如果是 RAR，请使用 --input 指向 .rar；如果已解压，请指向其中的 .json。"
        )

    try:
        layout, prefix = detect_layout(source)
    except ImportError as exc:
        raise RuntimeError("缺少 ijson，请执行：pip install ijson") from exc

    print("=" * 78)
    print("MP2018.6.1 DATASET / CRYSTAL STRUCTURE SCHEMA INSPECTOR")
    print("=" * 78)
    print("File          :", source)
    print("File size     :", f"{source.stat().st_size / 1024**3:.3f} GiB")
    print("JSON layout   :", layout)
    print("ijson prefix  :", prefix)
    print("Sample count  :", args.samples)
    print("=" * 78)

    field_presence = Counter()
    field_types = {}
    sample_count = 0

    for idx, record in enumerate(iter_records(source, layout, prefix)):
        if not isinstance(record, dict):
            continue
        sample_count += 1

        print(f"\n{'-' * 78}")
        print(f"RECORD {sample_count} (stream index approximately {idx})")
        print("-" * 78)
        print("Top-level fields:", list(record.keys()))

        for key, value in record.items():
            field_presence[key] += 1
            field_types.setdefault(key, Counter())[type_name(value)] += 1

        for key in ("mp_id", "material_id", "id", "jid", "formula",
                    "pretty_formula", "e_form", "formation_energy_peratom",
                    "formation_energy_per_atom", "energy"):
            if key in record:
                print(f"{key:30s}: {short_value(record[key], 250)}")

        print("\nTop-level field types:")
        for key, value in record.items():
            print(f"  {key:28s} {type_name(value):8s} {short_value(value, 120)}")

        candidates = find_candidates(record)
        if candidates:
            for key, value in candidates:
                print_structure_detail(key, value)
        else:
            print("\n[WARNING] No obvious structure field found among:",
                  "atoms / structure / crystal / lattice / sites / cif / poscar")

        if sample_count >= args.samples:
            break

    if sample_count == 0:
        raise RuntimeError(
            "没有读取到记录。可能 JSON 根节点不是数组/材料映射，"
            "请把 JSON 开头约 500 字节和报错发给我。"
        )

    print("\n" + "=" * 78)
    print(f"SAMPLE FIELD SUMMARY ({sample_count} records)")
    print("=" * 78)
    for key, count in field_presence.most_common():
        types = ", ".join(
            f"{t}:{n}" for t, n in field_types[key].most_common()
        )
        print(f"{key:32s} present={count:4d}/{sample_count} | {types}")

    print("\n" + "=" * 78)
    print("INSPECTION FINISHED")
    print("注意：本脚本只抽查前 N 条记录，不会修改原始数据集。")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect MP2018.6.1 JSON fields and crystal structure schema."
    )
    parser.add_argument(
        "--input", required=True,
        help="MP JSON path, or .rar archive (requires 7z/7zz/unrar)."
    )
    parser.add_argument("--samples", type=int, default=5,
                        help="Number of records to inspect (default: 5).")
    parser.add_argument("--extract-dir", default="./data/mp2018_6_1_extracted",
                        help="RAR extraction directory.")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    inspect(args)


if __name__ == "__main__":
    main()
