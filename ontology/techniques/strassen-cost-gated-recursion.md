# Recurse one Strassen level only when a memory read/write cost model says it pays (`strassen-cost-gated-recursion`)

- Category: `algo-selection`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Recurse one Strassen level only when a memory read/write cost model says it pays off

## Cases

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- Evidence: [source/backend/cpu/compute/StrassenMatmulComputor.cpp · StrassenMatrixComputor::_generateMatMul](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/compute/StrassenMatmulComputor.cpp)
- Use in training: Strassen only pays off for large matmuls; branch by size with a cost model
- Pitfalls: penalty is a per-core constant (FIXME comment); needs manual calibration per machine
- Pitfalls: Cannot recurse unless dims are multiples of 2x the pack unit; depth capped by maxDepth

```
float AComputeCost = 4 * ((float)eSub * lSub);
float BComputeCost = 4 * (float)lSub * bHSub * hP;
float CComputeCost = 7 * (float)eSub * hSub;
float saveCost = saveMatMulCost - (AComputeCost + BComputeCost + CComputeCost) * penalty;
if (saveCost <= 0.0f) return _generateBasicMatMul(...);
```

