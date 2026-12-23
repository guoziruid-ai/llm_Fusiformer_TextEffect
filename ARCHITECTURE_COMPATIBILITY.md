# Graph checkpoint compatibility verification

The supplied pure-graph archive was extracted and its `crysformer.py` model was instantiated alongside this package's `TextGuidedCrysformer` (DGL graph operations were not needed for state-dict construction).

| Check | Result |
|---|---:|
| Pure graph state-dict tensors | 399 |
| Pure graph parameter elements | 3,615,609 |
| Multimodal state-dict tensors without loading the text encoder | 595 |
| Graph subset tensors in multimodal model | 399 |
| Missing graph keys | 0 |
| Extra graph keys | 0 |
| Shape mismatches | 0 |
| Graph state-dict compatibility | PASS |

The graph subset is therefore an exact key-and-shape match for the supplied pure-graph `Crysformer` implementation at depth 6, embedding dimension 128, 8 heads, 80 edge RBF bins, 40 angle RBF bins, and one `e_form` output.

This verifies architecture/state-dict compatibility, not the identity or integrity of a future user-supplied `.pth`. At runtime, `load_graph_checkpoint()` computes the actual checkpoint SHA256 and graph parameter-element coverage; it aborts if coverage is below the configured threshold (default 98%).
