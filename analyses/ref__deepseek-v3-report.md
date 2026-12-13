# DeepSeek-V3 technical report (arXiv 2412.19437) — training infrastructure
Source: https://arxiv.org/abs/2412.19437

## Cluster and parallelism
2048 H800s (8 per node). PP16, EP64 (8 nodes), ZeRO-1 DP. No TP.

## DualPipe
A chunk is split into 4 components (attention / all-to-all dispatch / MLP / all-to-all combine) and forward and backward chunks are overlapped, with the SM ratio between communication and computation tuned by hand (code: deepseek-ai/DualPipe).

## Cross-node all-to-all
- At most 4 nodes per token (node-limited routing M=4). An average of 3.2 experts per node → up to 13 experts at the same communication cost.
- NVLink 160 GB/s ≈ 3.2x the 50 GB/s of IB. Send to the node over IB and forward within the node over NVLink.
- **20 SMs (10 channels)** of the H800's 132 saturate IB and NVLink. Warp specialization (dynamically adjusting the numbers of send, forward and receive warps), custom PTX, and automatic tuning of chunk size reduce L2 use.

## Memory saving
- Recompute RMSNorm and the MLA up-projection. EMA runs asynchronously on the CPU. MTP's embedding and output head are physically shared on the same PP rank.

## FP8 training
- Activations 1x128 tiles (128x1 for backward), weights 128x128 blocks. All tensors E4M3, online scaling.
- H800 FP8 accumulation is about 14 bits (ISCA paper: FP22, 13-bit mantissa) → K=4096 relative error about 2%. **Promote to CUDA-core FP32 every N_C=128 (4 WGMMAs)**.
- FP8 activation cache; the Linear input after attention uses E5M6 with power-of-2 scales; the MoE SwiGLU input is cached and the output recomputed. Adam moments in BF16, master and gradients in FP32. dispatch FP8, combine BF16.
- Kept in the original precision: embeddings, output head, MoE gate, normalization, attention.
- Relative loss error versus BF16 < 0.25%. 128x128 block quantization of activation gradients diverged on a 16B MoE at 300B tokens.

## Load balancing and MTP
- Auxiliary-loss-free: γ=0.001 (14.3T) → 0, sequence-wise auxiliary loss α=0.0001. Ablation: HumanEval 40.2→46.3 at 228.7B.
- MTP D=1, λ=0.3 (10T) → 0.1. Second-token acceptance rate 85~90%, TPS 1.8x.

## Inference deployment
Prefill at least 4 nodes (TP4 DP8 EP32, 32 redundant experts, rebalanced about every 10 minutes). Decode 40 nodes (TP4 DP80 EP320, one expert per GPU, 64 GPUs hold redundant and shared experts). In decode, one microbatch's attention overlaps the other's dispatch+MoE+combine, and MoE uses a few SMs.

## Cost
Pretraining 2664K + extension 119K + post-training 5K = 2788K H800 GPU-hours ($5.576M), 180K GPU-hours per 1T tokens.

## Hardware recommendations
Higher FP8 accumulation precision, native support for tile/block scales, online quantization fused with memory access, and a coprocessor that offloads communication from the SMs.
