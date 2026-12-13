# Backward recomputes P=softmax(QK^T) from LSE instead of storing it; dQ accumulated atomically in an FP32 buffer then post-processed (`recompute-in-backward`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-bandwidth`
- Repositories: 3

Also known as: Do not store the intermediate state h in the forward pass and recompute it in backward (reverse scan reverse_scan.cuh) / In backward, recompute P=softmax(QK^T) from LSE instead of storing it; dQ is accumulated atomically into an FP32 buffer then postprocessed / Recompute P in backward from the saved L (recomputation instead of storing activations)

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/flash_bwd_kernel_sm90.h · FlashAttnBwdSm90](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_bwd_kernel_sm90.h), [hopper/flash_bwd_postprocess_kernel.h · dQaccum conversion](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_bwd_postprocess_kernel.h), [hopper/flash_bwd_preprocess_kernel.h · Precompute dO·O dot product (D)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_bwd_preprocess_kernel.h)
- Use in training: For memory-heavy intermediates (N^2), store only statistics (LSE) and recompute in backward
- Pitfalls: Atomic dQ accumulation has nondeterministic summation order -> separate deterministic mode needed

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [tests/test_attention.py · flash backward tests](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_attention.py)
- Use in training: Replace large intermediates with recomputation in memory-limited training

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- Evidence: [csrc/selective_scan/selective_scan_bwd_kernel.cuh · selective_scan_bwd_kernel](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_bwd_kernel.cuh), [csrc/selective_scan/reverse_scan.cuh · BlockReverseScan](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/reverse_scan.cuh)
- Use in training: Not storing the (B,L,D,N)-sized state tensor saves N-fold memory

