# Mamba-2 SSD: matmul (tensor cores) within chunks (`chunkwise-parallel-recurrence`)

- Category: `algo-selection`
- Bottleneck: `activation-memory`, `iteration-count`, `memory-roundtrip`, `tensor-core-underuse`
- Repositories: 2

Also known as: Mamba-2 SSD - a 5-stage decomposition with matmul (tensor cores) inside chunks and only inter-chunk state passed sequentially (cumsum->chunk_state->state_passing->bmm->chunk_scan) / Per chunk (BT), keep state h[BK,BV] in FP32 registers, compute h ← decay·h + K^T V with tl.dot, store h only at chunk boundaries (every BS)

## Cases

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- Evidence: [fla/ops/common/chunk_h.py · chunk_fwd_kernel_h](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- Use in training: Turn decayed linear recurrences (discounted returns, eligibility traces) into chunked matmuls to use tensor cores
- Pitfalls: At the end of a partial chunk b_g_last - b_g becomes positive, exp2 overflows → 0*inf=nan, masked with tl.where (code comment)
- Pitfalls: Compute offsets in int64 (overflow on long sequences)

```
b_h = tl.zeros([BK, BV], dtype=tl.float32)
for i_t in range(NT):
    if i_t_int64 % NTS == 0: tl.store(p_h, b_h.to(...))        # store state only every BS
    b_h *= exp2(b_g_last)                                       # accumulated decay at chunk end
    b_v = (b_v * exp2(b_g_last - b_g)[:, None]).to(b_v.dtype)  # relative decay within chunk
    b_h += tl.dot(b_k, b_v)
```

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- Evidence: [mamba_ssm/ops/triton/ssd_combined.py · _mamba_chunk_scan_combined_fwd](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_combined.py), [mamba_ssm/ops/triton/ssd_state_passing.py · _state_passing_fwd](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_state_passing.py)
- Use in training: Turning the recurrence into "parallel matmul within chunks + short sequential across chunks" lets tensor cores be used rather than a scan
- Pitfalls: The chunk size trades off tensor-core efficiency (large) against the O(C^2) cost within a chunk (small)

