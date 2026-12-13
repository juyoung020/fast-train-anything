# Column-wise quantize/prune using upper Cholesky factor of inverse layer Hessian (2XX^T), compensate error into remaining columns (OBS), lazy 128-column block updates (`hessian-obs-error-compensation`)

- Category: `quantization`
- Bottleneck: `algorithmic-complexity`, `correctness-risk`, `ill-conditioning`, `memory-capacity`
- Repositories: 3

Also known as: Accumulate the GPTQ Hessian in chunks under a byte budget (reusing an FP32 staging buffer), recover from Cholesky failure with damping candidates / BlockLDLQ - block LDL decomposition of the Hessian to propagate vector quantization error to remaining columns (equivalent to GPTQ) / Column-wise quantize/prune with the upper Cholesky factor of the per-layer Hessian (2XX^T) inverse, compensating error into remaining columns (OBS), lazy updates in 128-column blocks

## Cases

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- Evidence: [lib/algo/quip.py · incoherence_preprocess (Lhr) / low_rank_preprocess](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py)
- Use in training: The second-order error correction framework is the same for vector quantization

### [IST-DASLab/sparsegpt](../../analyses/IST-DASLab__sparsegpt.md)

- Evidence: [sparsegpt.py · SparseGPT.fasterprune](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py), [sparsegpt.py · SparseGPT.add_batch](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py)
- Use in training: Baseline method to sparsify or low-bit a trained policy/value net without retraining, minimizing error with a few hundred calibration samples, to cut rollout inference cost
- Pitfalls: dead inputs with zero Hessian diagonal get H=1, W=0; adding 1% (percdamp) of the mean diagonal as damping keeps Cholesky from failing
- Pitfalls: TF32 off (allow_tf32=False) for Hessian/update precision
- Pitfalls: Hessian accumulated as a running mean (H *= n/(n+tmp)) to keep scale independent of sample count

```
H = torch.linalg.cholesky(H); H = torch.cholesky_inverse(H)
H = torch.linalg.cholesky(H, upper=True); Hinv = H
err1 = (w - q) / d
W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
...
W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])   # lazy update as one GEMM at block end
```

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel/quantization/gptq.py · GPTQ.resolve_hessian_chunk_size / recover_damped_hessian_factor](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- Use in training: Accumulate second-order statistics of large layers in memory-budgeted chunks and recover from factorization failure by increasing damping
- Pitfalls: _can_accumulate_into check so two addmm_ calls never write the same accumulator concurrently

