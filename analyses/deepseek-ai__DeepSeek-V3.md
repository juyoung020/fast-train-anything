# deepseek-ai/DeepSeek-V3 (inference demo + report)
Report summary: [ref__deepseek-v3-report](ref__deepseek-v3-report.md).
## Code techniques
- **FP8 block quantization (Triton)** `inference/kernel.py`: `act_quant_kernel` uses an amax/448 scale per 128 elements (2^ceil(log2) with the ue8m0 option), and `fp8_gemm_kernel` accumulates `tl.dot(a,b)*a_s*b_s` in FP32 every BLOCK_K=128 loop. Because the scale is multiplied per block, it is exact even if the K-axis scale differs. Autotune BLOCK_M 16~64, N 32~128, stages 3~6, num_warps 8.
- **MLA absorption (mla-weight-absorption)**: `attn_impl='absorb'` stores only kv_cache (kv_lora_rank) and pe_cache (rope dimension); q_nope is multiplied by the first part of wkv_b to get latent-space scores, and the output by the latter part.
- **Group-limited routing (node-limited-group-routing)** + **bias balancing (aux-loss-free-bias-balancing)**: `Gate.forward`: the bias is only for selection, weights use the original scores.
## Anti-patterns
The demo `MoE.forward` has host synchronization from `bincount().tolist()` + a Python loop over experts.
Source: https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/kernel.py , https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py
