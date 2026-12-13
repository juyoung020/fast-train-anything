# areal-project/AReaL — fully asynchronous LLM RL

## Overview
Disaggregated (training and inference on different GPUs) fully asynchronous RL. The documentation explains the algorithm-system coupling well (docs/en/algorithms/async.md, prox_approx.md, sequence_packing.md).

## Speed claims
| Claim | Condition |
|---|---|
| 2.77x over synchronous | boba², README (paper) |
| The synchronous setting is usually 2x slower | async.md |
| 27% shorter with the proximal log-probability approximation (207→163 min/300 steps) | GSM8K |

## Techniques
- **Off-policy cap**: max_head_offpolicyness (2–8); with mask_stale_tokens only old tokens are excluded from the loss (denominator, reward and advantage kept).
- **Decoupled PPO**: π_behave (generation), π_proximal (one step earlier), π_θ. Clipping is relative to the proximal policy, and IS is relative to the behavior policy.
- **Proximal log-probability approximation**: α = (v_prox − v_behave)/(v_θ − v_behave), log π_prox ≈ log π_behave + α(log π_θ − log π_behave): removes one forward pass.
- **Packing**: FFD / KK selection, max_tokens_per_mb.
- **Asynchronous checkpoint**: DCP async_save + pinned-memory staging, a single worker thread, and a separate process group for the background barrier.

## Verification
Compare with a synchronous baseline (off-policy 0), and first check the reward increase on the test set.

## Sources
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/README.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/async.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/prox_approx.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/sequence_packing.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/areal/utils/async_checkpoint.py
