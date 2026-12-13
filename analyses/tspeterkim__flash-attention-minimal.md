# tspeterkim/flash-attention-minimal — FlashAttention forward in 100 lines of CUDA

## Overview
An FA1 forward written to match the paper's notation: Br=Bc=32, Q/K/V/S tiles in smem, and m (row max) and l (row sum) updated online. It is FP32, one thread handles one output row, and there is no backward pass. For learning the principle.

## Speed claims
| Target | Value | Baseline | Condition |
|---|---|---|---|
| Attention forward Self CUDA time | 3.908 ms | Manual implementation 52.545 ms | T4, bench.py default size |

According to the README, for long sequences and large blocks the per-row thread dot product is slow and it actually falls behind.

## Techniques
### 1. Online-softmax tiling (online-softmax-flash-tiling)
```
row_m_new = max(row_m_prev, row_m);
row_l_new = exp(row_m_prev - row_m_new)*row_l_prev + exp(row_m - row_m_new)*row_l;
O = (1/row_l_new) * (row_l_prev*exp(row_m_prev-row_m_new)*O + exp(row_m-row_m_new)*PV);
```
Does not build the N×N score matrix in HBM.

## Anti-patterns
- Because of the FA1 loop order (outer K/V, inner Q), O, m and l are read from HBM and written back at every outer iteration. FA2 makes Q the outer loop so O stays in registers to the end.
- Does not use tensor cores (it is in a separate branch).

## Verification and measurement
In bench.py, after `torch.allclose(minimal_result, manual_result, rtol=0, atol=1e-02)` the time is compared with torch.autograd.profiler.

Evidence: https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/flash.cu
