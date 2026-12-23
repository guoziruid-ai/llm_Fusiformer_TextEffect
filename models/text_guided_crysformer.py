"""Crysformer graph backbone with the text-guidance modules from the
Graph--clustering-optimization branch of llm_Fusiformer.

The graph parameter names intentionally match the supplied pure-graph
Crysformer checkpoint (atom_embedding, edge_embedding, angle_embedding,
blocks.*.g_update.*, blocks.*.lg_update.*, regression_head).
"""
from functools import partial
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import dgl
import dgl.function as fn
from dgl.nn import AvgPooling
from dgl.nn.functional import edge_softmax
from torch import nn


class RBFExpansion(nn.Module):
    """SchNet-style radial basis expansion; compatible with graph checkpoint."""
    def __init__(self, vmin: float = 0.0, vmax: float = 8.0, bins: int = 40,
                 lengthscale: Optional[float] = None):
        super().__init__()
        self.vmin = vmin
        self.vmax = vmax
        self.bins = bins
        self.register_buffer("centers", torch.linspace(vmin, vmax, bins))
        if lengthscale is None:
            self.lengthscale = float((self.centers[1] - self.centers[0]).item())
            self.gamma = 1.0 / self.lengthscale
        else:
            self.lengthscale = float(lengthscale)
            self.gamma = 1.0 / (self.lengthscale ** 2)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (distance.unsqueeze(1) - self.centers) ** 2)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers,
                 act_layer=nn.ReLU):
        super().__init__()
        self.num_layers = num_layers
        hidden = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k)
            for n, k in zip([input_dim] + hidden, hidden + [output_dim])
        )
        self.act = act_layer(inplace=True)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class TextCrossAttention(nn.Module):
    """Per-head text-conditioned gating used by the referenced branch.

    The branch first pools the encoder's token states to one vector per
    material. This module then uses each node/edge feature as Q and the
    material vector as K,V, repeated according to graph batch sizes.
    """
    def __init__(self, dim, text_dim, num_heads, use_bias=True, drop=0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.text_dim = text_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_linear = nn.Linear(dim, dim, bias=use_bias)
        self.kv_linear = nn.Linear(text_dim, dim * 2, bias=use_bias)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(drop)

    def forward(self, x, text_emb, batch_num_items=None, zero_signal=False):
        if zero_signal:
            return torch.zeros_like(x)
        if text_emb is None:
            raise ValueError("Text guidance is enabled but text_emb is None")
        if batch_num_items is None:
            raise ValueError("batch_num_items is required for batched text guidance")
        repeats = batch_num_items.to(device=text_emb.device, dtype=torch.long)
        text_expanded = torch.repeat_interleave(text_emb, repeats, dim=0)
        if text_expanded.shape[0] != x.shape[0]:
            raise RuntimeError(
                "Text/graph batch mismatch: repeated text rows "
                f"{text_expanded.shape[0]} != graph items {x.shape[0]}"
            )
        q = self.q_linear(x).reshape(-1, self.num_heads, self.head_dim)
        kv = self.kv_linear(text_expanded).reshape(
            -1, 2, self.num_heads, self.head_dim
        )
        k, v = kv.unbind(1)
        weights = torch.einsum("bhd,bhd->bh", q, k) * self.scale
        weights = torch.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        out = torch.einsum("bh,bhd->bhd", weights, v).reshape(-1, self.dim)
        return self.out_proj(out)


class GraphConditionalAttention(nn.Module):
    def __init__(self, dim, num_heads, use_bias=True, drop=0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv_linear = nn.Linear(dim, dim * 3, bias=use_bias)
        self.c_linear = nn.Linear(dim, dim, bias=use_bias)
        self.gated = nn.Tanh()
        self.h_proj = nn.Linear(dim, dim)
        self.e_proj = nn.Linear(dim, dim)

    def forward(self, g, h, e):
        g = g.local_var()
        qkv = self.qkv_linear(h).reshape(-1, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(1)
        c = self.gated(self.c_linear(e).reshape(-1, self.num_heads, self.head_dim))
        g.ndata["q"] = q
        g.ndata["k"] = k
        g.ndata["v"] = v
        g.apply_edges(fn.u_mul_v("k", "q", "score"))
        score = g.edata.pop("score") * c
        attn = score.sum(-1, keepdims=True) * self.scale
        g.edata["attn"] = edge_softmax(g, attn)
        g.update_all(fn.u_mul_e("v", "attn", "v"), fn.sum("v", "h"))
        h_out = self.h_proj(g.ndata.pop("h").reshape(-1, self.dim))
        e_out = self.e_proj(score.reshape(-1, self.dim))
        return h_out, e_out, score.mean(dim=1)


class GraphCrossAttention(nn.Module):
    def __init__(self, dim, num_heads, use_bias=True, drop=0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_linear = nn.Linear(dim, dim, bias=use_bias)
        self.kv_linear = nn.Linear(dim, dim * 2, bias=use_bias)
        self.h_proj = nn.Linear(dim, dim)

    def forward(self, g, h, e):
        g = g.local_var()
        q = self.q_linear(h).reshape(-1, self.num_heads, self.head_dim)
        kv = self.kv_linear(e).reshape(-1, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(1)
        g.ndata["q"] = q
        g.edata["k"] = k
        g.apply_edges(fn.v_dot_e("q", "k", "attn"))
        attn = edge_softmax(g, g.edata.pop("attn") * self.scale)
        g.edata["v"] = attn * v
        g.update_all(fn.copy_e("v", "m"), fn.sum("m", "h"))
        return self.h_proj(g.ndata.pop("h").reshape(-1, self.dim))


class TextGuidedCrysformerLayer(nn.Module):
    """Graph Crysformer layer with optional text guidance before graph updates."""
    def __init__(self, dim, text_dim, num_heads, use_bias=False, mlp_ratio=2.0,
                 drop=0.0, act_layer=nn.ReLU, norm_layer=nn.LayerNorm):
        super().__init__()
        # Added text modules; graph module names below match pure Crysformer.
        self.text_cross_attn_node = TextCrossAttention(dim, text_dim, num_heads, use_bias, drop)
        self.norm_text_node = norm_layer(dim)
        self.text_cross_attn_edge = TextCrossAttention(dim, text_dim, num_heads, use_bias, drop)
        self.norm_text_edge = norm_layer(dim)

        self.graph_cross_attn = GraphCrossAttention(dim, num_heads, use_bias, drop)
        self.norm_graph = norm_layer(dim)
        self.graph_cond_attention = GraphConditionalAttention(dim, num_heads, use_bias, drop)
        self.norm_cond_h = norm_layer(dim)
        self.norm_cond_e = norm_layer(dim)
        self.mlp_h = MLP(dim, int(dim * mlp_ratio), dim, 2, act_layer)
        self.mlp_e = MLP(dim, int(dim * mlp_ratio), dim, 2, act_layer)
        self.norm_mlp_h = norm_layer(dim)
        self.norm_mlp_e = norm_layer(dim)

    def forward(self, g, h, e, text_emb, batch_num_nodes, batch_num_edges,
                enable_text_guidance=True, zero_text=False):
        if enable_text_guidance:
            text_h = self.text_cross_attn_node(
                h, text_emb, batch_num_nodes, zero_signal=zero_text
            )
            h = self.norm_text_node(h + text_h)
            text_e = self.text_cross_attn_edge(
                e, text_emb, batch_num_edges, zero_signal=zero_text
            )
            e = self.norm_text_edge(e + text_e)

        h = self.norm_graph(h + self.graph_cross_attn(g, h, e))
        h_update, e_update, _ = self.graph_cond_attention(g, h, e)
        h = self.norm_cond_h(h + h_update)
        e = self.norm_cond_e(e + e_update)
        h = self.norm_mlp_h(h + self.mlp_h(h))
        e = self.norm_mlp_e(e + self.mlp_e(e))
        return h, e


class TextGuidedCrysformerBlock(nn.Module):
    def __init__(self, dim, text_dim, num_heads, use_bias=False, mlp_ratio=2.0,
                 drop=0.0, act_layer=nn.ReLU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.g_update = TextGuidedCrysformerLayer(
            dim, text_dim, num_heads, use_bias, mlp_ratio, drop, act_layer, norm_layer
        )
        self.lg_update = TextGuidedCrysformerLayer(
            dim, text_dim, num_heads, use_bias, mlp_ratio, drop, act_layer, norm_layer
        )

    def forward(self, g, x, y, lg, z, text_emb,
                batch_num_nodes_g, batch_num_edges_g,
                batch_num_nodes_lg, batch_num_edges_lg,
                enable_text_guidance=True, zero_text=False):
        # Update line graph first, then the crystal graph, matching pure Crysformer.
        y, z = self.lg_update(
            lg, y, z, text_emb, batch_num_nodes_lg, batch_num_edges_lg,
            enable_text_guidance, zero_text
        )
        x, y = self.g_update(
            g, x, y, text_emb, batch_num_nodes_g, batch_num_edges_g,
            enable_text_guidance, zero_text
        )
        return x, y, z


class TextGuidedCrysformer(nn.Module):
    """Frozen pretrained graph backbone plus trainable text-guidance adapters.

    All parameters belonging to the supplied pure-graph checkpoint are frozen,
    including the regression head. Only newly introduced text-specific modules
    are trainable: ``text_proj`` and the node/edge text-attention + normalization
    layers. Frozen graph operations remain in the autograd graph so gradients can
    flow through them to the text adapters.
    """
    def __init__(self, targets=None, depth=6, edge_input_dim=80,
                 triplet_input_dim=40, embed_dim=128, num_heads=8,
                 mlp_ratio=2.0, use_bias=True, text_hidden_size=768,
                 text_encoder_path=None, load_text_encoder=False,
                 freeze_text_encoder=True):
        super().__init__()
        targets = targets or ["e_form"]
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        act_layer = nn.ReLU
        self.targets = list(targets)
        self.embed_dim = int(embed_dim)
        self.freeze_text_encoder = bool(freeze_text_encoder)

        # Names and dimensions match the pure graph checkpoint.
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

        self.text_proj = nn.Sequential(
            nn.Linear(int(text_hidden_size), embed_dim),
            norm_layer(embed_dim),
            act_layer(),
        )
        # Create all trainable graph/text-fusion layers before loading the frozen
        # encoder. This keeps their random initialization identical across modes.
        self.blocks = nn.ModuleList([
            TextGuidedCrysformerBlock(
                dim=embed_dim,
                text_dim=embed_dim,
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

        self.text_encoder = None
        if load_text_encoder:
            if not text_encoder_path:
                raise ValueError("text_encoder_path is required when load_text_encoder=True")
            from transformers import AutoModel
            self.text_encoder = AutoModel.from_pretrained(
                text_encoder_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            if self.freeze_text_encoder:
                for parameter in self.text_encoder.parameters():
                    parameter.requires_grad = False
                self.text_encoder.eval()

        self._graph_backbone_frozen = False

    @staticmethod
    def _is_text_adapter_parameter(name: str) -> bool:
        """Return True only for parameters introduced by text conditioning."""
        return (
            name.startswith("text_proj.")
            or ".text_cross_attn_node." in name
            or ".text_cross_attn_edge." in name
            or ".norm_text_node." in name
            or ".norm_text_edge." in name
        )

    def freeze_graph_backbone(self, mode: str = "graph_text"):
        """Freeze every pure-graph checkpoint parameter.

        The pretrained regression head is included in the frozen graph model.
        ``graph_only`` is inference-only. ``graph_text`` and ``shuffled_text``
        train all text adapters. ``zero_text`` trains only the text-conditioned
        normalization layers, because the zero-signal attention path bypasses
        the Q/K/V projections and text projection.
        """
        mode = str(mode).lower()
        if mode not in {"graph_only", "graph_text", "shuffled_text", "zero_text"}:
            raise ValueError(f"Unsupported freeze mode: {mode}")
        graph_frozen_numel = 0
        text_trainable_numel = 0
        text_adapter_frozen_numel = 0
        frozen_encoder_numel = 0
        trainable_names = []

        for name, parameter in self.named_parameters():
            if name.startswith("text_encoder."):
                parameter.requires_grad_(False)
                frozen_encoder_numel += parameter.numel()
            elif self._is_text_adapter_parameter(name):
                if mode in {"graph_text", "shuffled_text"}:
                    should_train = True
                elif mode == "zero_text":
                    should_train = ".norm_text_node." in name or ".norm_text_edge." in name
                else:
                    should_train = False
                parameter.requires_grad_(should_train)
                if should_train:
                    text_trainable_numel += parameter.numel()
                    trainable_names.append(name)
                else:
                    text_adapter_frozen_numel += parameter.numel()
            else:
                parameter.requires_grad_(False)
                graph_frozen_numel += parameter.numel()

        self._graph_backbone_frozen = True
        self._enforce_frozen_modules_eval()
        return {
            "graph_frozen_parameters": int(graph_frozen_numel),
            "text_adapter_trainable_parameters": int(text_trainable_numel),
            "text_adapter_frozen_parameters": int(text_adapter_frozen_numel),
            "online_text_encoder_frozen_parameters": int(frozen_encoder_numel),
            "trainable_parameter_names": trainable_names,
            "mode": mode,
            "policy": "freeze_all_checkpoint_initialized_graph_parameters_train_only_text_adapters",
            "regression_head_frozen": True,
        }

    def _enforce_frozen_modules_eval(self):
        """Keep frozen graph modules in eval mode (notably regression Dropout)."""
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

    def encode_text(self, text_input):
        """Encode online tokens or project an offline pooled embedding cache.

        Cached vectors are produced by the same frozen encoder and masked-mean
        pooling operation used below. text_proj remains trainable in both paths.
        """
        if torch.is_tensor(text_input):
            pooled = text_input
        else:
            if self.text_encoder is None:
                raise RuntimeError(
                    "Token input was supplied but the text encoder was not loaded. "
                    "Provide text_embedding from the offline cache or load the encoder."
                )
            context = torch.no_grad() if self.freeze_text_encoder else torch.enable_grad()
            with context:
                outputs = self.text_encoder(
                    input_ids=text_input["input_ids"],
                    attention_mask=text_input.get("attention_mask"),
                )
                hidden = outputs.last_hidden_state
                mask = text_input.get("attention_mask")
                if mask is None:
                    pooled = hidden.mean(dim=1)
                else:
                    mask = mask.unsqueeze(-1).to(dtype=hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        projection_dtype = self.text_proj[0].weight.dtype
        return self.text_proj(pooled.to(dtype=projection_dtype))

    def forward(self, inputs):
        graph = inputs.get("graph_input")
        if graph is None or len(graph) != 2:
            raise ValueError("inputs['graph_input'] must contain [crystal_graph, line_graph]")
        g, lg = graph
        g = g.local_var()
        lg = lg.local_var()

        mode = str(inputs.get("text_mode", "graph_text")).lower()
        if mode not in {"graph_only", "graph_text", "shuffled_text", "zero_text"}:
            raise ValueError(f"Unsupported text_mode={mode!r}")
        enable_text = mode != "graph_only"
        zero_text = mode == "zero_text"

        batch_num_nodes_g = g.batch_num_nodes()
        batch_num_edges_g = g.batch_num_edges()
        batch_num_nodes_lg = lg.batch_num_nodes()
        batch_num_edges_lg = lg.batch_num_edges()

        if mode in {"graph_text", "shuffled_text"}:
            cached_embedding = inputs.get("text_embedding")
            tokens = inputs.get("text")
            text_input = cached_embedding if cached_embedding is not None else tokens
            if text_input is None:
                raise ValueError(
                    f"text input is required for mode={mode}; provide tokens or cached pooled embeddings"
                )
            text_emb = self.encode_text(text_input)
        elif zero_text:
            text_emb = torch.zeros(
                len(batch_num_nodes_g), self.embed_dim,
                device=g.device, dtype=self.atom_embedding.weight.dtype
            )
        else:
            text_emb = None

        z = self.angle_embedding(lg.edata.pop("angle"))
        x = self.atom_embedding(g.ndata.pop("atomic_numbers") - 1)
        y = self.edge_embedding(g.edata.pop("distance"))

        for block in self.blocks:
            x, y, z = block(
                g, x, y, lg, z, text_emb,
                batch_num_nodes_g, batch_num_edges_g,
                batch_num_nodes_lg, batch_num_edges_lg,
                enable_text_guidance=enable_text,
                zero_text=zero_text,
            )
        return self.regression_head(self.readout(g, x))

    def train(self, mode: bool = True):
        super().train(mode)
        self._enforce_frozen_modules_eval()
        if self.text_encoder is not None and self.freeze_text_encoder:
            self.text_encoder.eval()
        return self
