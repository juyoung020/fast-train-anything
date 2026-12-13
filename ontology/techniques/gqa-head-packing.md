# In decode attention stack the Q heads sharing one K/V head (GQA group) along the MMA M axis to use tensor cores (`gqa-head-packing`)

- Category: `attention-kernels`
- Bottleneck: `low-occupancy`, `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 2

Also known as: In GQA, pack multiple Q heads sharing one KV along the M axis to improve tile occupancy (efficiency comparison heuristic) / In decode attention, stack the Q-head group sharing one K/V head (GQA group) on the MMA M axis to use tensor cores

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/heuristics.h · should_pack_gqa](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/heuristics.h)
- Use in training: Pack heads for short queries (decoding) to share KV loads

```
float nopack_gqa_efficiency = float(seqlen_q) / float(round_up(seqlen_q, blockM));
float pack_gqa_efficiency = float(seqlen_q * qhead_per_khead) / float(round_up(seqlen_q * qhead_per_khead, blockM));
return nopack_gqa_efficiency < 0.9 * pack_gqa_efficiency;
```

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/kernels/xqa/defines.h · HEAD_GRP_SIZE](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/defines.h), [cpp/kernels/xqa/mha_sm90.cu · ctaNbQHeads, gemm0M](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- Use in training: For attention that degenerates to matrix-vector like batch-1 decode, gather queries sharing the same K/V (GQA heads, beams, draft tokens) on the M axis to make it matrix-matrix and read KV only once
- Pitfalls: A small group wastes work when rounded up to M=64 - when Q length is small and fixed as in speculative decoding, switch to SWAP AB (tokens on the M axis)

```
// nbQHeads / nbKHeads for MQA/GQA
#define HEAD_GRP_SIZE 8
inline constexpr uint32_t ctaNbValidQHeads = headGrpSize * beamWidth;
inline constexpr uint32_t ctaNbQHeads = roundUp(ctaNbValidQHeads, swapAB ? 8U : 64U);
inline constexpr uint32_t gemm0M = (swapAB ? gemm0CtaTileNbTokens : ctaNbQHeads);
```

