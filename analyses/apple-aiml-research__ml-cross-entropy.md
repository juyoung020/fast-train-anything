# apple-aiml-research/ml-cross-entropy — Cut Cross-Entropy

## Overview
A Triton kernel that does not build the LM-loss logit matrix [N,V] in global memory. Forward = indexed_dot (target logit) + lse_forward (tile matmul + online logsumexp). Backward = recompute logits per tile → softmax gradient → dE·dC.

## Claims
Gemma 2 2B: loss memory 24GB → 1MB, classifier-head training memory 28GB → 1GB, no loss in speed or convergence (README).

## Techniques
- **softmax-sparsity-grad-filter**: if the block's |softmax - onehot| is all below filter_eps, return (when both gradients are filtered), exploiting that most probabilities are near 0.
- **vocab-reorder-by-avg-logit**: the average logit is stored in the forward pass, and the vocabulary order is decided by argsort before backward so that negligible elements gather in the same block.
- **spinlock-blocked-accumulate**: dE is accumulated into the same row by programs of several vocabulary blocks → n_locks spinlocks per D interval (atomic_cas/atomic_xchg) + evict_last load/store, optional Kahan 2Sum.
- Variants: cce (default) / torch_compile (fast but memory-heavy) / cce_kahan / cce_kahan_full_c (for pretraining) / cce_exact (reference).
- L2 reuse with GROUP_B tile grouping (the usual Triton matmul convention).

## Verification
Comparison tests against torch references (loss, backward, lse, z-loss, vocab parallel, FSDP2).

## Sources
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/README.md
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_backward.py
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce.py
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_lse_forward.py
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/indexed_dot.py
