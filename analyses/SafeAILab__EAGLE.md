# SafeAILab/EAGLE — feature-level speculative decoding

## Overview
EAGLE-1 (feature-extrapolating draft head) → EAGLE-2 (confidence-based dynamic tree) → EAGLE-3 (fusion of low, mid and high layer features + test simulation during training). The output distribution is the same as ordinary decoding (lossless).

## Speed claims
| Version | Claim | Condition |
|---|---|---|
| EAGLE-1 | 3x over ordinary, 2x over Lookahead, 1.6x over Medusa | Vicuna 13B, 2x RTX 3090 fp16 |
| EAGLE-2 | 4x over ordinary | 13B |
| EAGLE-3 | 5.6x over ordinary | 13B |

## Techniques
1. **Feature-level draft head** (`cnets.py` Model): shares the target model's lm_head and embeddings, one decoder layer.
2. **Dynamic tree** (`topK_genrate`): per depth cu_scores = child log-probability + parent cumulative → expand only the top top_k, and at the end select the global top total_tokens (63), building the tree mask from parents. Verification is one `tree_decoding` + `evaluate_posterior` (cumprod acceptance length).
3. **Preallocated KV** (`kv_cache.py`): only accepted tokens are copy_.

## Anti-patterns
- The tree mask is generated with .tolist() + a Python loop (host synchronization).

## Use in training
- Useful when rollout latency is the bottleneck and the batch is small. For large batches, spare GPU compute shrinks and the gain diminishes (measurement needed).

## Sources
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/README.md
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/kv_cache.py
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/evaluation/speed.py
