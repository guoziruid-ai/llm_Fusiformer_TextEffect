"""CFID-guided Crysformer with a frozen pretrained graph backbone.

The graph-side module names and tensor shapes intentionally match the pure
Crysformer implementation in ``crysformer.py`` so that a pure-graph checkpoint
can be loaded without changing its graph weights.  Only the CFID-specific
projection, attention, and normalization modules are newly introduced.

CFID is supplied as one global 1119-dimensional descriptor per crystal.  It is
projected to the graph embedding dimension and used to condition both crystal
nodes and bond/line-graph edge states at every Crysformer block.  The attention
operation follows the existing Fusiformer text-guidance implementation: it is
per-head global conditioning (head-wise gating), not token-level attention over
1119 separate descriptor tokens.
"""
from __future__ import annotations

from functools import partial
from typing import Optional

import torch
from torch import nn
import dgl
from dgl.nn import AvgPooling

# Reuse the exact graph-side implementations used by TextGuidedCrysformer.
# Their parameter names/shapes match the original Crysformer checkpoint.
from .text_guided_crysformer import (
    RBFExpansion,
    MLP,
    GraphConditionalAttention,
    GraphCrossAttention,
)


class CFIDCrossAttention(nn.Module):
    """Inject one projected CFID vector into each node/edge state.

    For each graph item, its descriptor is repeated over the corresponding
    number of nodes or edges.  A graph state supplies Q, while the global CFID
    vector supplies K and V.  The score is normalized across attention heads,
    matching the existing text-guidance branch for a controlled comparison.
    """

    def __init__(self, dim: int, cfid_dim: int, num_heads: int,
                 use_bias: bool = True, drop: float = 0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.cfid_dim = int(cfid_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.q_linear = nn.Linear(self.dim, self.dim, bias=use_bias)
        self.kv_linear = nn.Linear(self.cfid_dim, self.dim * 2, bias=use_bias)
        self.out_proj = nn.Linear(self.dim, self.dim)
        self.dropout = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cfid_emb: Optional[torch.Tensor],
                batch_num_items: Optional[torch.Tensor] = None,
                zero_signal: bool = False) -> torch.Tensor:
        if zero_signal:
            return torch.zeros_like(x)
        if cfid_emb is None:
            raise ValueError("CFID guidance is enabled but cfid_emb is None")
        if batch_num_items is None:
            raise ValueError("batch_num_items is required for batched CFID guidance")

        repeats = batch_num_items.to(device=cfid_emb.device, dtype=torch.long)
        cfid_expanded = torch.repeat_interleave(cfid_emb, repeats, dim=0)
        if cfid_expanded.shape[0] != x.shape[0]:
            raise RuntimeError(
                "CFID/graph batch mismatch: repeated CFID rows "
                f"{cfid_expanded.shape[0]} != graph items {x.shape[0]}"
            )

        q = self.q_linear(x).reshape(-1, self.num_heads, self.head_dim)
        kv = self.kv_linear(cfid_expanded).reshape(
            -1, 2, self.num_heads, self.head_dim
        )
        k, v = kv.unbind(1)
        weights = torch.einsum("bhd,bhd->bh", q, k) * self.scale
        weights = torch.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        out = torch.einsum("bh,bhd->bhd", weights, v).reshape(-1, self.dim)
        return self.out_proj(out)


class CFIDGuidedCrysformerLayer(nn.Module):
    """One Crysformer graph layer with CFID conditioning before graph updates."""

    def __init__(self, dim: int, cfid_dim: int, num_heads: int,
                 use_bias: bool = False, mlp_ratio: float = 2.0,
                 drop: float = 0.0, act_layer=nn.ReLU,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        # New CFID-only parameters.  Names are used by the freeze/checkpoint code.
        self.cfid_cross_attn_node = CFIDCrossAttention(
            dim, cfid_dim, num_heads, use_bias, drop
        )
        self.norm_cfid_node = norm_layer(dim)
        self.cfid_cross_attn_edge = CFIDCrossAttention(
            dim, cfid_dim, num_heads, use_bias, drop
        )
        self.norm_cfid_edge = norm_layer(dim)

        # The following graph modules retain the original Crysformer names.
        self.graph_cross_attn = GraphCrossAttention(dim, num_heads, use_bias, drop)
        self.norm_graph = norm_layer(dim)
        self.graph_cond_attention = GraphConditionalAttention(
            dim, num_heads, use_bias, drop
        )
        self.norm_cond_h = norm_layer(dim)
        self.norm_cond_e = norm_layer(dim)
        self.mlp_h = MLP(dim, int(dim * mlp_ratio), dim, 2, act_layer)
        self.mlp_e = MLP(dim, int(dim * mlp_ratio), dim, 2, act_layer)
        self.norm_mlp_h = norm_layer(dim)
        self.norm_mlp_e = norm_layer(dim)

    def forward(self, graph, h, e, cfid_emb, batch_num_nodes,
                batch_num_edges, enable_cfid=True, zero_cfid=False):
        if enable_cfid:
            h_cfid = self.cfid_cross_attn_node(
                h, cfid_emb, batch_num_nodes, zero_signal=zero_cfid
            )
            h = self.norm_cfid_node(h + h_cfid)
            e_cfid = self.cfid_cross_attn_edge(
                e, cfid_emb, batch_num_edges, zero_signal=zero_cfid
            )
            e = self.norm_cfid_edge(e + e_cfid)

        h = self.norm_graph(h + self.graph_cross_attn(graph, h, e))
        h_update, e_update, _ = self.graph_cond_attention(graph, h, e)
        h = self.norm_cond_h(h + h_update)
        e = self.norm_cond_e(e + e_update)
        h = self.norm_mlp_h(h + self.mlp_h(h))
        e = self.norm_mlp_e(e + self.mlp_e(e))
        return h, e


class CFIDGuidedCrysformerBlock(nn.Module):
    """Line-graph update followed by crystal-graph update."""

    def __init__(self, dim: int, cfid_dim: int, num_heads: int,
                 use_bias: bool = False, mlp_ratio: float = 2.0,
                 drop: float = 0.0, act_layer=nn.ReLU,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.g_update = CFIDGuidedCrysformerLayer(
            dim, cfid_dim, num_heads, use_bias, mlp_ratio, drop,
            act_layer, norm_layer,
        )
        self.lg_update = CFIDGuidedCrysformerLayer(
            dim, cfid_dim, num_heads, use_bias, mlp_ratio, drop,
            act_layer, norm_layer,
        )

    def forward(self, graph, x, y, line_graph, z, cfid_emb,
                batch_num_nodes_g, batch_num_edges_g,
                batch_num_nodes_lg, batch_num_edges_lg,
                enable_cfid=True, zero_cfid=False):
        # Keep the update order identical to the original Crysformer block.
        y, z = self.lg_update(
            line_graph, y, z, cfid_emb,
            batch_num_nodes_lg, batch_num_edges_lg,
            enable_cfid, zero_cfid,
        )
        x, y = self.g_update(
            graph, x, y, cfid_emb,
            batch_num_nodes_g, batch_num_edges_g,
            enable_cfid, zero_cfid,
        )
        return x, y, z


class CFIDGuidedCrysformer(nn.Module):
    """Frozen pure-graph Crysformer plus trainable CFID adapters.

    Modes:
      * ``graph_only``: no CFID signal; all model parameters frozen.
      * ``graph_cfid``: aligned CFID; train CFID projection and adapters.
      * ``shuffled_cfid``: deliberately mismatched CFID; train adapters.
      * ``zero_cfid``: zero CFID signal; train only CFID-conditioned norms.

    The regression head is always frozen with the graph checkpoint.  This
    preserves the experimental protocol used by the text-effect branch.
    """

    MODES = {"graph_only", "graph_cfid", "shuffled_cfid", "zero_cfid"}

    def __init__(self, targets=None, depth: int = 6,
                 edge_input_dim: int = 80, triplet_input_dim: int = 40,
                 embed_dim: int = 128, num_heads: int = 8,
                 mlp_ratio: float = 2.0, use_bias: bool = True,
                 cfid_dim: int = 1119):
        super().__init__()
        targets = targets or ["e_form"]
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        act_layer = nn.ReLU
        self.targets = list(targets)
        self.embed_dim = int(embed_dim)
        self.cfid_dim = int(cfid_dim)

        # Pure-graph parameter names/shapes match crysformer.Crysformer.
        self.atom_embedding = nn.Embedding(95, embed_dim)
        self.edge_embedding = nn.Sequential(
            RBFExpansion(vmin=0, vmax=8.0, bins=edge_input_dim),
            nn.Linear(edge_input_dim, embed_dim),
            norm_layer(embed_dim),
            act_layer(),
        )
        self.angle_embedding = nn.Sequential(
            RBFExpansion(vmin=-1, vmax=1.0, bins=triplet_input_dim),
            nn.Linear(triplet_input_dim, embed_dim),
            norm_layer(embed_dim),
            act_layer(),
        )

        # New descriptor encoder: 1119 -> 128 by default.
        self.cfid_proj = nn.Sequential(
            nn.Linear(self.cfid_dim, embed_dim),
            norm_layer(embed_dim),
            act_layer(),
        )

        self.blocks = nn.ModuleList([
            CFIDGuidedCrysformerBlock(
                dim=embed_dim,
                cfid_dim=embed_dim,
                num_heads=num_heads,
                use_bias=use_bias,
                mlp_ratio=mlp_ratio,
                act_layer=act_layer,
                norm_layer=norm_layer,
            )
            for _ in range(depth)
        ])
        self.readout = AvgPooling()
        self.regression_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, len(self.targets)),
        )
        self._graph_backbone_frozen = False

    @staticmethod
    def _is_cfid_adapter_parameter(name: str) -> bool:
        return (
            name.startswith("cfid_proj.")
            or ".cfid_cross_attn_node." in name
            or ".cfid_cross_attn_edge." in name
            or ".norm_cfid_node." in name
            or ".norm_cfid_edge." in name
        )

    def freeze_graph_backbone(self, mode: str):
        mode = str(mode).lower()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported CFID mode: {mode}")

        graph_frozen = 0
        cfid_trainable = 0
        cfid_frozen = 0
        trainable_names = []
        for name, parameter in self.named_parameters():
            if self._is_cfid_adapter_parameter(name):
                if mode in {"graph_cfid", "shuffled_cfid"}:
                    should_train = True
                elif mode == "zero_cfid":
                    should_train = (
                        ".norm_cfid_node." in name or ".norm_cfid_edge." in name
                    )
                else:
                    should_train = False
                parameter.requires_grad_(should_train)
                if should_train:
                    cfid_trainable += parameter.numel()
                    trainable_names.append(name)
                else:
                    cfid_frozen += parameter.numel()
            else:
                parameter.requires_grad_(False)
                graph_frozen += parameter.numel()

        self._graph_backbone_frozen = True
        self._enforce_frozen_modules_eval()
        return {
            "mode": mode,
            "graph_frozen_parameters": int(graph_frozen),
            "cfid_adapter_trainable_parameters": int(cfid_trainable),
            "cfid_adapter_frozen_parameters": int(cfid_frozen),
            "trainable_parameter_names": trainable_names,
            "regression_head_frozen": True,
            "policy": "freeze_all_checkpoint_initialized_graph_parameters_train_only_cfid_adapters",
        }

    def _enforce_frozen_modules_eval(self):
        """Keep checkpoint-initialized graph modules in eval mode."""
        if not self._graph_backbone_frozen:
            return
        self.atom_embedding.eval()
        self.edge_embedding.eval()
        self.angle_embedding.eval()
        self.regression_head.eval()
        for block in self.blocks:
            for layer in (block.g_update, block.lg_update):
                for name in (
                    "graph_cross_attn", "norm_graph", "graph_cond_attention",
                    "norm_cond_h", "norm_cond_e", "mlp_h", "mlp_e",
                    "norm_mlp_h", "norm_mlp_e",
                ):
                    getattr(layer, name).eval()

    def forward(self, inputs):
        graph = inputs.get("graph_input")
        if graph is None or len(graph) != 2:
            raise ValueError("inputs['graph_input'] must contain [crystal_graph, line_graph]")
        g, lg = graph
        g = g.local_var()
        lg = lg.local_var()

        mode = str(inputs.get("cfid_mode", "graph_cfid")).lower()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported cfid_mode={mode!r}")
        enable_cfid = mode != "graph_only"
        zero_cfid = mode == "zero_cfid"

        batch_num_nodes_g = g.batch_num_nodes()
        batch_num_edges_g = g.batch_num_edges()
        batch_num_nodes_lg = lg.batch_num_nodes()
        batch_num_edges_lg = lg.batch_num_edges()

        if mode in {"graph_cfid", "shuffled_cfid"}:
            cfid_input = inputs.get("cfid_embedding")
            if cfid_input is None:
                raise ValueError(f"cfid_embedding is required for mode={mode}")
            if cfid_input.ndim != 2 or cfid_input.shape[1] != self.cfid_dim:
                raise ValueError(
                    f"Expected CFID shape [batch,{self.cfid_dim}], got {tuple(cfid_input.shape)}"
                )
            cfid_dtype = self.cfid_proj[0].weight.dtype
            cfid_emb = self.cfid_proj(cfid_input.to(dtype=cfid_dtype))
        elif zero_cfid:
            cfid_emb = torch.zeros(
                int(batch_num_nodes_g.shape[0]), self.embed_dim,
                device=g.device, dtype=self.atom_embedding.weight.dtype,
            )
        else:
            cfid_emb = None

        z = self.angle_embedding(lg.edata.pop("angle"))
        x = self.atom_embedding(g.ndata.pop("atomic_numbers") - 1)
        y = self.edge_embedding(g.edata.pop("distance"))

        for block in self.blocks:
            x, y, z = block(
                g, x, y, lg, z, cfid_emb,
                batch_num_nodes_g, batch_num_edges_g,
                batch_num_nodes_lg, batch_num_edges_lg,
                enable_cfid=enable_cfid,
                zero_cfid=zero_cfid,
            )
        return self.regression_head(self.readout(g, x))

    def train(self, mode: bool = True):
        super().train(mode)
        self._enforce_frozen_modules_eval()
        return self
