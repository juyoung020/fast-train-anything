# apple-aiml-research/ml-ane-transformers analysis

## Overview
Reference Transformer implementation for ANE deployment and an optimized HF distilbert. Commit `590eb35`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| Up to 10x faster, 14x lower peak memory | README.md | iPhone 13 iOS16, distilbert seq128 |

## Techniques
1. **(B,C,1,S) layout + 1x1 Conv2d** (`reference/layer_norm.py`, `multihead_attention.py`). LayerNorm computes the channel-axis mean directly.
2. **Per-head splitting**: after `q.split`, an einsum per head. K is transposed only once.
3. **Equivalent-parameter remapping hook**: the LayerNorm scale/bias order difference is corrected by `bias/weight` so the original checkpoint loads as is.

## Verification and measurement
Output PSNR against the original. Time uses rough_timeit (no warmup); real comparisons use the Xcode performance report.

## Sources
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/multihead_attention.py
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/layer_norm.py
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/huggingface/distilbert.py
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/testing_utils.py
- https://machinelearning.apple.com/research/apple-neural-engine
