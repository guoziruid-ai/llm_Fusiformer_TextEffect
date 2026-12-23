"""MP 2018.6.1 JSON -> Crysformer graph/line-graph + optional text embedding.

Graph construction is intentionally copied from the validated JARVIS experiment
loader so the structure preprocessing remains unchanged between JARVIS and MP.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .mp_split_utils import load_valid_records, sha256_file
from .mp_text_cache import load_text_embedding_cache


def _compute_angle(edges):
    r1 = -edges.src["offset"]
    r2 = edges.dst["offset"]
    cosine = torch.sum(r1 * r2, dim=1) / (
        torch.linalg.vector_norm(r1, dim=1) * torch.linalg.vector_norm(r2, dim=1) + 1e-6
    )
    return {"angle": torch.clamp(cosine, -1.0, 1.0).float()}


def make_derangement(n, seed):
    """Deterministically permute indices with no fixed points when n > 1."""
    if n <= 1:
        return list(range(n))
    base = list(range(n))
    for attempt in range(256):
        candidate = base.copy()
        random.Random(seed + attempt).shuffle(candidate)
        if all(i != candidate[i] for i in range(n)):
            return candidate
    return base[1:] + base[:1]


class MPCrystalDataset(Dataset):
    def __init__(self, records, split_ids, *, mode="graph_text", tokenizer=None,
                 text_max_length=512, cutoff=8.0, max_neighbors=12,
                 shuffle_text_seed=1234, text_cache=None, text_cache_index=None):
        self.records = records
        self.split_ids = list(split_ids)
        self.mode = mode
        self.tokenizer = tokenizer
        self.text_max_length = int(text_max_length)
        self.cutoff = float(cutoff)
        self.max_neighbors = int(max_neighbors)
        self.text_cache = text_cache
        self.text_cache_index = text_cache_index or {}
        needs_text = mode in {"graph_text", "shuffled_text"}
        if needs_text and tokenizer is None and text_cache is None:
            raise ValueError(f"A tokenizer or MP precomputed text cache is required for mode={mode}")
        self.text_source_ids = self.split_ids
        if mode == "shuffled_text":
            perm = make_derangement(len(self.split_ids), shuffle_text_seed)
            self.text_source_ids = [self.split_ids[j] for j in perm]

    def __len__(self):
        return len(self.split_ids)

    def _build_graphs(self, record):
        import dgl
        from jarvis.core.atoms import Atoms
        from jarvis.core.graphs import nearest_neighbor_edges, build_undirected_edgedata

        atoms = Atoms.from_dict(record["atoms"])
        edges = nearest_neighbor_edges(
            atoms=atoms,
            cutoff=self.cutoff,
            max_neighbors=self.max_neighbors,
            use_canonize=True,
        )
        src, dst, offsets = build_undirected_edgedata(atoms, edges)
        src = torch.as_tensor(src, dtype=torch.int64)
        dst = torch.as_tensor(dst, dtype=torch.int64)
        offsets = torch.as_tensor(offsets, dtype=torch.float32)

        graph = dgl.graph((src, dst), num_nodes=int(atoms.num_atoms))
        graph.ndata["atomic_numbers"] = torch.as_tensor(atoms.atomic_numbers, dtype=torch.long)
        graph.edata["offset"] = offsets

        line_graph = graph.line_graph(shared=True)
        line_graph.apply_edges(_compute_angle)
        if "offset" in line_graph.ndata:
            line_graph.ndata.pop("offset")
        graph.edata.pop("offset")
        graph.edata["distance"] = torch.linalg.vector_norm(offsets, dim=1).float()
        return graph, line_graph

    def _encode_text(self, text):
        encoded = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.text_max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0).long(),
            "attention_mask": encoded["attention_mask"].squeeze(0).long(),
        }

    def __getitem__(self, index):
        material_id = self.split_ids[index]
        record = self.records[material_id]
        graph, line_graph = self._build_graphs(record)

        text_input = None
        if self.mode in {"graph_text", "shuffled_text"}:
            source_id = self.text_source_ids[index]
            if self.text_cache is not None:
                cache_row = self.text_cache_index[source_id]
                row = np.array(self.text_cache[cache_row], dtype=np.float32, copy=True)
                text_input = torch.from_numpy(row)
            else:
                text_input = self._encode_text(self.records[source_id].get("_description", ""))

        target = torch.tensor([record["_target"]], dtype=torch.float32)
        meta = {
            "mp_id": material_id,
            "formula": str(record.get("formula", "")),
            "target": float(record["_target"]),
        }
        return [graph, line_graph], text_input, target, meta


def collate_crystals(samples, text_mode):
    import dgl
    graph_pairs, text_rows, targets, metadata = zip(*samples)
    batched_graph = dgl.batch([pair[0] for pair in graph_pairs])
    batched_line_graph = dgl.batch([pair[1] for pair in graph_pairs])
    inputs = {
        "graph_input": [batched_graph, batched_line_graph],
        "text": None,
        "text_embedding": None,
        "text_mode": text_mode,
    }
    if all(isinstance(row, torch.Tensor) for row in text_rows):
        inputs["text_embedding"] = torch.stack(text_rows, dim=0)
    elif all(isinstance(row, dict) for row in text_rows):
        inputs["text"] = {
            "input_ids": torch.stack([row["input_ids"] for row in text_rows], dim=0),
            "attention_mask": torch.stack([row["attention_mask"] for row in text_rows], dim=0),
        }
    return inputs, torch.stack(targets, dim=0), list(metadata)


def load_split_datasets(data_path, split_path, target, mode, tokenizer=None,
                        text_max_length=512, cutoff=8.0, max_neighbors=12,
                        shuffle_seed=1234, allow_data_hash_mismatch=False,
                        text_cache_path=None, text_encoder_path=None,
                        require_full_coverage=True):
    with Path(split_path).open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("target") != target:
        raise ValueError(f"Split target {manifest.get('target')!r} != requested {target!r}")

    current_hash = sha256_file(data_path)
    if current_hash != manifest.get("dataset_sha256") and not allow_data_hash_mismatch:
        raise ValueError(
            "MP dataset SHA256 differs from split manifest. Use the exact prepared JSON "
            "or pass --allow_data_hash_mismatch only after verifying all IDs and labels."
        )

    records, filtered, raw_count = load_valid_records(
        data_path, target=target, require_description=True, include_atoms=True
    )
    split_ids = [manifest["train_ids"], manifest["val_ids"], manifest["test_ids"]]
    if not all(isinstance(group, list) for group in split_ids):
        raise ValueError("MP split manifest must contain train_ids, val_ids and test_ids lists")
    all_ids = [item for group in split_ids for item in group]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("MP split manifest contains overlapping material IDs")
    missing = [item for item in all_ids if item not in records]
    if missing:
        raise ValueError(f"MP split contains IDs absent from dataset: {missing[:10]}")
    if require_full_coverage:
        unused = set(records) - set(all_ids)
        if unused:
            raise ValueError(
                f"Canonical MP split does not cover the complete valid dataset: "
                f"{len(unused)} records unused; examples={sorted(unused)[:10]}"
            )

    text_cache = None
    text_cache_index = None
    cache_report = None
    if mode in {"graph_text", "shuffled_text"} and text_cache_path:
        text_cache, text_cache_index, cache_report = load_text_embedding_cache(
            text_cache_path, records, text_field="description",
            max_length=text_max_length, text_encoder_path=text_encoder_path,
        )

    datasets = []
    for split_name, ids in zip(("train", "val", "test"), split_ids):
        datasets.append(MPCrystalDataset(
            records, ids, mode=mode, tokenizer=tokenizer,
            text_max_length=text_max_length, cutoff=cutoff,
            max_neighbors=max_neighbors,
            shuffle_text_seed=shuffle_seed + {"train": 0, "val": 1, "test": 2}[split_name],
            text_cache=text_cache, text_cache_index=text_cache_index,
        ))

    data_report = {
        "dataset_family": "MP2018.6.1",
        "raw_count": raw_count,
        "valid_count": len(records),
        "filtered_counts": filtered,
        "data_sha256": current_hash,
        "text_cache": cache_report,
    }
    return tuple(datasets), manifest, data_report
