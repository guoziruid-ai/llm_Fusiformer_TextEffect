# Frozen Graph Backbone Protocol (V3)

## Objective

Evaluate whether the newly added text-conditioning pathway improves prediction while the supplied pure-graph Crysformer checkpoint remains unchanged.

## Frozen parameters

Every parameter belonging to the supplied pure-graph checkpoint is frozen in every mode:

- `atom_embedding`
- `edge_embedding`
- `angle_embedding`
- all graph/line-graph message-passing modules in `blocks.*`
- graph conditional attention and MLP modules
- all original graph normalization modules
- `regression_head`

The graph checkpoint is loaded first, then `freeze_graph_backbone(mode=...)` is applied. The graph modules are also held in evaluation mode after every `model.train()` call, including the regression head's Dropout.

The frozen graph modules are **not** wrapped in `torch.no_grad()`. This is intentional: in F1/F2, gradients must propagate through the fixed graph operations to the trainable text adapters that inject features into node and edge representations.

## Trainable parameters by mode

| Mode | Trainable parameters | Behavior |
|---|---|---|
| `graph_only` (F0) | none | Frozen checkpoint evaluated on JARVIS; no optimizer and no training epochs |
| `graph_text` (F1) | `text_proj`, Node/Edge `TextCrossAttention`, `norm_text_node`, `norm_text_edge` | Correct material-description pairing |
| `shuffled_text` (F2) | Same as F1 | Description pairing shuffled within each split |
| `zero_text` (F3) | `norm_text_node`, `norm_text_edge` only | Text attention returns zero signal; only the newly added text-conditioning normalization layers can adapt |

For the supplied architecture (`depth=6`, `embed_dim=128`, `num_heads=8`), expected trainable counts are:

- F0: 0
- F1: 1,689,984
- F2: 1,689,984
- F3: 6,144

The graph model has 3,615,489 trainable parameter elements (plus 120 RBF-center buffer elements in the checkpoint state); all are frozen. The original checkpoint reports 399 state tensors and 3,615,609 total parameter/buffer elements.

## Interpretation

F0 is a direct frozen-graph transfer baseline. F1 tests whether text adapters can improve the frozen graph predictor. F2 tests whether correct material-text alignment matters. F3 controls for the trainable text-conditioning normalization layers without semantic text signal.

Because F0 is evaluation-only, do not interpret it as a newly trained graph-only model on JARVIS. It is the supplied pretrained graph checkpoint evaluated on the JARVIS split.
