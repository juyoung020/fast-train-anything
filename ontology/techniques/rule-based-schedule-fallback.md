# Hand-written rule optimization: tensor cores first (pad if shapes don't fit) (`rule-based-schedule-fallback`)

- Category: `codegen`
- Bottleneck: `developer-time`, `low-occupancy`, `register-pressure`, `tensor-core-underuse`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Apply hand-picked schedule rules per op type (matmul, gemv, reduction, elementwise) without tuning; tuning optional / Hand-rule optimization - tensor cores first (padding if not aligned), matrix-vector with 8 threads per row and 4 rows per thread, small output reductions with local group 16, otherwise upcast 3/4 as a register tile (max 32)

## Cases

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [python/tvm/s_tir/dlight/gpu/gemv.py · GEMV.apply (LOAD_V_SHARED, LOAD_V_VEC=8, UNROLL=256, TS/TR=16/32)](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/gemv.py), [python/tvm/s_tir/dlight/gpu/matmul.py · Matmul.get_configs](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py)
- Use in training: For shapes that change often during training, compile immediately with rule-based default schedules instead of long autotuning
- Pitfalls: Needs separate per-target settings (CUDA/Metal/ROCm)

```
# rfactor: reduce to tx * vec_c
rf = sch.rfactor(tr_vec_c, 0)
# rfactor: reduce to tx
rf2 = sch.rfactor(tr, 0)
# When warp shuffle is not able, cross-thread allreduce
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- Evidence: [tinygrad/codegen/opt/heuristic.py · hand_coded_optimizations](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/heuristic.py)
- Use in training: Default kernel-configuration rules to use without tuning (matrix-vector split, small-reduction group, register-upcast cap 32)
- Pitfalls: Small masked axes (<=7) are upcast first - but in image mode skipped if remaining global work items are below OCCUPANCY_FLOOR (4096)

```
MV_BLOCKSIZE, MV_THREADS_PER_ROW, MV_ROWS_PER_THREAD = getenv("MV_BLOCKSIZE", 4), getenv("MV_THREADS_PER_ROW", 8), getenv("MV_ROWS_PER_THREAD", 4)
if resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) <= (240 if ... "QCOM" else 2048), False):
    k.apply_opt(Opt(OptOps.SPLIT, axis, (16, AxisType.LOCAL, True)))
while resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) >= 1024) and (k.upcast_size() < 32):
```

