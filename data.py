"""Load the MEGNet formation-energy snapshot for the DGL Crysformer."""

import json
import math
import random
import re
from pathlib import Path
from zipfile import ZipFile

MP2018_COUNTS = (60_000, 5_000, 4_239)
MP2018_SEED = 123
SPLITS = ("train", "val", "test")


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


def read_megnet(path, targets=("e_form",)):
    """Stream the JSON array and retain only the fields consumed by this model."""
    records = {}
    with Path(path).open(encoding="utf-8") as source:
        for item in _iter_records(source):
            material_id = item.get("id") or item.get("mp_id") or item.get("material_id")
            if not isinstance(material_id, str):
                raise ValueError("Each record needs a string id, mp_id or material_id")
            if material_id in records:
                raise ValueError(f"Duplicate material ID in MEGNet: {material_id}")
            values = []
            for target in targets:
                value = item.get(target)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Invalid {target} for {material_id}: {value!r}")
                values.append(value)
            records[material_id] = (item["atoms"], values, item.get("e_form"))
    return records


def split_megnet(records, *, split_file=None, counts=None, ratios=None, seed=MP2018_SEED):
    """Return material IDs in split order, using the original JSON order for shuffling."""
    if sum(option is not None for option in (split_file, counts, ratios)) > 1:
        raise ValueError("Specify only one of split_file, counts and ratios")
    if split_file is not None:
        path = Path(split_file)
        if path.suffix == ".zip":
            with ZipFile(path) as archive, archive.open("megnet_e_form.json") as source:
                manifest = json.load(source)
        else:
            with path.open(encoding="utf-8") as source:
                manifest = json.load(source)

        groups = []
        seen = set()
        for name in SPLITS:
            entries = manifest[name] if name in manifest else manifest[f"id_{name}"]
            if not isinstance(entries, (dict, list)) or not entries:
                raise ValueError(f"Invalid or empty {name} split")
            ids = list(entries)
            for material_id in ids:
                if material_id not in records or material_id in seen:
                    raise ValueError(f"Unknown or repeated material ID in {name}: {material_id}")
                if isinstance(entries, dict):
                    actual_energy = records[material_id][2]
                    if not isinstance(actual_energy, (int, float)) or not math.isclose(
                        actual_energy, float(entries[material_id]), rel_tol=1e-9, abs_tol=1e-9
                    ):
                        raise ValueError(f"Formation energy differs from the split file for {material_id}")
                seen.add(material_id)
            groups.append(ids)
        return tuple(groups)

    if ratios is not None:
        if len(ratios) != 3 or any(not 0 < ratio < 1 for ratio in ratios):
            raise ValueError("Expected three positive split ratios summing to 1")
        if not math.isclose(sum(ratios), 1):
            raise ValueError("Expected three positive split ratios summing to 1")
        counts = tuple(int(len(records) * ratio) for ratio in ratios)
    elif counts is None:
        counts = MP2018_COUNTS
        if len(records) != sum(counts):
            raise ValueError(f"Expected {sum(counts)} MP 2018.6.1 records, got {len(records)}")

    if len(counts) != 3 or any(count <= 0 for count in counts) or sum(counts) > len(records):
        raise ValueError("Expected three positive split sizes with no overlap")
    n_train, n_val, n_test = counts
    ids = list(records)
    random.Random(seed).shuffle(ids)
    return ids[:n_train], ids[-(n_val + n_test):-n_test], ids[-n_test:]


def get_dataset(data_path, *, targets=("e_form",), split_file=None, counts=None, ratios=None, seed=MP2018_SEED):
    records = read_megnet(data_path, targets)
    splits = split_megnet(records, split_file=split_file, counts=counts, ratios=ratios, seed=seed)
    return tuple(CrystalDataset(ids, records) for ids in splits)


def compute_angle(edges):
    """Compute bond angle cosines from bond displacement vectors."""
    import torch
    # line graph edge: (a, b), (b, c)
    # `a -> b -> c`
    # use law of cosines to compute angles cosines
    # negate src bond so displacements are like `a <- b -> c`
    # cos(theta) = ba \dot bc / (||ba|| ||bc||)
    r1 = -edges.src["offset"]
    r2 = edges.dst["offset"]
    bond_cosine = torch.sum(r1 * r2, dim=1) / (
        torch.norm(r1, dim=1) * torch.norm(r2, dim=1) + 1e-6
    )
    bond_cosine = torch.clamp(bond_cosine, -1, 1)
    return {"angle": bond_cosine.float()}


class CrystalDataset:
    """Map-style dataset with a crystal graph, line graph and a target vector per item."""

    def __init__(self, material_ids, records):
        self.material_ids = material_ids
        self.records = [records[material_id] for material_id in material_ids]

    def __len__(self):
        return len(self.material_ids)

    def __getitem__(self, index):
        import dgl
        import torch
        from jarvis.core.atoms import Atoms
        from jarvis.core.graphs import build_undirected_edgedata, nearest_neighbor_edges

        atom_dict, targets, _ = self.records[index]
        atoms = Atoms.from_dict(atom_dict)
        edges = nearest_neighbor_edges(atoms, cutoff=8.0, max_neighbors=12, use_canonize=True)
        source, destination, offsets = build_undirected_edgedata(atoms, edges)
        graph = dgl.graph((source, destination), num_nodes=atoms.num_atoms)
        graph.ndata["atomic_numbers"] = torch.as_tensor(atoms.atomic_numbers, dtype=torch.long)
        graph.edata["offset"] = offsets
        line_graph = graph.line_graph(shared=True)
        line_graph.apply_edges(compute_angle)
        line_graph.ndata.pop("offset")
        graph.edata.pop("offset")
        graph.edata["distance"] = torch.linalg.vector_norm(offsets, dim=1).float()
        return {"graph_input": [graph, line_graph]}, torch.tensor(targets, dtype=torch.float32)

    @staticmethod
    def collate(samples):
        import dgl
        import torch

        inputs, labels = zip(*samples)
        graphs, line_graphs = zip(*(item["graph_input"] for item in inputs))
        return {"graph_input": [dgl.batch(graphs), dgl.batch(line_graphs)]}, torch.stack(labels)

    def collect(self):
        return self.collate
