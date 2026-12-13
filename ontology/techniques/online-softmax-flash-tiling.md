# FA3-class attention written with tile ops (row_max, sub_row, exp2, mul_row, div_row), folding log2e*scale constants (`online-softmax-flash-tiling`)

- Category: `attention-kernels`
- Bottleneck: `activation-memory`, `instruction-throughput`, `memory-bandwidth`, `memory-capacity`, `memory-roundtrip`, `register-pressure`
- Repositories: 12

Also known as: Educational flash attention CUDA (Q tile in registers, K/V tiles in smem, online max/sum) and a register-spill variant / FA1 order (outer K/V tiles, inner Q tiles) + m·l online rescaling / FA3-class attention written with tile ops (row_max, sub_row, exp2, mul_row, div_row), folding the log2e*scale constant / Long Softmax and Simple FlashAttention puzzles - block-wise online max/sum / Online softmax - max and normalizing sum in a single read (rescaling) / Online softmax for CE (2 loads + 1 store), exp2 + LOG2_E / Online softmax tiled attention (row max/sum rescale, exp2f(x*scale_log2 - max_scaled)) / Online softmax with exp2(x·scale·log2e - max), pre-multiplying log2e into the scale so it is a single FFMA / The FlashAttention-2 forward saves the output O together with the per-row logsumexp L (for backward recomputation) / Tiled attention that never writes QK^T to HBM using online softmax (row max and sum accumulation rescaling), exp2 + log2e scaling / exp2f instead of exp - pre-multiply A by log2e / softmax with 1 load + 1 store (online max/sum) instead of 2 loads - 1.5x effective bandwidth

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/softmax.h · Softmax::max_get_scale / online_softmax / rescale_o / scale_apply_exp2](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/softmax.h)
- Effect: claim: 10x memory savings at seq 2K, 20x at 4K; source: README.md; conditions: A100, vs standard attention
- Use in training: Use FA for transformer policy/world-model training; custom attention variants should follow the same rescale scheme
- Pitfalls: If an entire row is masked, max=-inf -> Check_inf branch prevents NaN

```
scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);   // 1 FFMA + MUFU.EX2
row_sum(mi) = row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);   // store LSE
```

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- Evidence: [quack/softmax.py · softmax kernel](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/quack/softmax.py), [media/2025-07-10-membound-sol.md · NCU profile (softmax kernel)](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- Effect: claim: Triton kernel (2 loads) saturates DRAM yet achieves only ~2.0 TB/s effective, about 2/3; source: media/2025-07-10-membound-sol.md; conditions: H100
- Use in training: Measure as 'required bytes/time' (effective bandwidth); looking only at actual DRAM throughput misses redundant loads
- Pitfalls: Saturated DRAM throughput differs from 'effective (model) throughput' - redundant reloads stay slow even when saturated

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- Evidence: [kernels/attention/mha_h100/mha_h100.cu · attend_ker consumer loop](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu)
- Use in training: Write custom attention variants quickly with tile-level primitives

```
warp::row_max(max_vec, att_block, max_vec);
warp::mul(att_block, att_block, 1.44269504089f*0.125f);   // log2(e) * 1/sqrt(64)
warp::sub_row(att_block, att_block, max_vec_scaled);
warp::exp2(att_block, att_block);
warp::mul_row(o_reg, o_reg, max_vec_last_scaled);
warpgroup::mma_AB(o_reg, att_block_mma, v_smem[...]);
```

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- Evidence: [softmax/kernels/online_1.cu · online softmax](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/kernels/online_1.cu)
- Effect: claim: 124.1ms -> 88.1ms (1.39x); source: softmax/README.md; conditions: GTX 1050Ti, 1024x32768
- Use in training: Read policy-output softmax and log-probabilities once instead of twice

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- Evidence: [lecture_012/flash_attention.cu · flash_attention_k (B_r=8, B_c=32, d=128)](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_012/flash_attention.cu), [lecture_012/flash_attention_spilling_from_registers.cu · spill comparison variant](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_012/flash_attention_spilling_from_registers.cu)
- Use in training: Structure that avoids writing the N^2 matrix to HBM for attention policies over long observation sequences
- Pitfalls: accumulator arrays exceeding registers spill to local memory; difference shown in a separate file

```
float l_i[B_r_over_bdy];
float m_i[B_r_over_bdy];
float O_i[B_r_over_bdy][d_over_bdx];   // output accumulator in registers
```

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- Evidence: [src/liger_kernel/ops/cross_entropy.py · liger_cross_entropy_kernel ([Online softmax] first pass)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/cross_entropy.py)
- Use in training: Large-row softmax loss in one statistics pass + one output pass
- Pitfalls: If B*T*V exceeds int32, program_id*stride overflows -> cast to int64 (code comment)

```
# Online softmax: 2 loads + 1 store (compared with 3 loads + 1 store for the safe softmax)
m = float("-inf"); d = 0.0
```

### [srush/Triton-Puzzles](../../analyses/srush__Triton-Puzzles.md)

- Evidence: [Triton-Puzzles.ipynb · Puzzle 8: Long Softmax / Puzzle 9: Simple FlashAttention](https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb)
- Use in training: Long-row softmax in a single read

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [tests/test_attention.py · _attention_and_lse / _test_flash_forward_pass](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_attention.py), [tests/adapters.py · get_flashattention_autograd_function_triton](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py)
- Use in training: In attention-policy training, store only L (N values) instead of the N^2 probability matrix and recompute in backward
- Pitfalls: The PyTorch version (tile loop) and the Triton version share the same autograd.Function interface - both verified by the same tests

```
L = torch.logsumexp(S, dim=-1)
...
torch.testing.assert_close(o, o_ref, rtol=1e-2, atol=1e-2)
torch.testing.assert_close(l, l_ref, rtol=1e-2, atol=1e-2)
```

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- Evidence: [csrc/selective_scan/selective_scan_fwd_kernel.cuh · kLog2e = M_LOG2E](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- Use in training: Fold constants for repeated exp and use exp2f (one MUFU.EX2 instruction)

```
// Multiply the real part of A with LOG2E so we can use exp2f instead of expf.
```

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- Evidence: [examples/flash_attention/example_mha_fwd_bshd.py · flashattn](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_mha_fwd_bshd.py)
- Use in training: Basic form of an attention kernel

```
scale = (1.0 / dim) ** 0.5 * 1.44269504  # log2(e)
acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/tutorials/06-fused-attention.py · _attn_fwd_inner](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- Use in training: In transformer-policy training with long sequences and large observation tokens, attention memory O(N^2) -> O(N)
- Pitfalls: To use exp2 instead of exp, pre-multiply the scale by log2(e) to merge it into one FMA
- Pitfalls: Backward must store logsumexp (M) and recompute P

```
qk = tl.dot(q, k)
m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
qk = qk * qk_scale - m_ij[:, None]
p = tl.math.exp2(qk)                      # qk_scale = sm_scale * 1.44269504 (1/ln2)
alpha = tl.math.exp2(m_i - m_ij)
acc = acc * alpha[:, None]
acc = tl.dot(p.to(dtype), v, acc)
```

### [tspeterkim/flash-attention-minimal](../../analyses/tspeterkim__flash-attention-minimal.md)

- Evidence: [flash.cu · forward_kernel](https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/flash.cu)
- Use in training: The shortest starting point for understanding the memory-saving principle of attention policies
- Pitfalls: With the FA1 loop order, O, m and l are read and written in HBM at every outer iteration - FA2 loops Q outermost and keeps O in registers
- Pitfalls: One thread does the whole d-dimensional dot product of a row -> no tensor cores (separate tensorcore branch)

```
float row_m_new = max(row_m_prev, row_m);
float row_l_new = (__expf(row_m_prev - row_m_new) * row_l_prev) + (__expf(row_m - row_m_new) * row_l);
O[...] = (1 / row_l_new) * ((row_l_prev * __expf(row_m_prev - row_m_new) * O[...])
                            + (__expf(row_m - row_m_new) * pv));
```

