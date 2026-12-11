# 디코드 어텐션에서 K/V 헤드 하나를 공유하는 Q 헤드 묶음(GQA 그룹)을 MMA 의 M 축으로 쌓아 텐서코어 사용 (`gqa-head-packing`)

- 분류: `attention-kernels`
- 병목: `low-occupancy`, `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 2개

다른 이름: GQA 에서 KV 하나를 공유하는 여러 Q 헤드를 M 축에 묶어 타일 채움률 개선(효율 비교 휴리스틱) / 디코드 어텐션에서 K/V 헤드 하나를 공유하는 Q 헤드 묶음(GQA 그룹)을 MMA 의 M 축으로 쌓아 텐서코어 사용

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/heuristics.h · should_pack_gqa](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/heuristics.h)
- 학습에 쓰는 법: 짧은 쿼리(디코딩) 에서 헤드를 묶어 KV 로드를 공유

```
float nopack_gqa_efficiency = float(seqlen_q) / float(round_up(seqlen_q, blockM));
float pack_gqa_efficiency = float(seqlen_q * qhead_per_khead) / float(round_up(seqlen_q * qhead_per_khead, blockM));
return nopack_gqa_efficiency < 0.9 * pack_gqa_efficiency;
```

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/kernels/xqa/defines.h · HEAD_GRP_SIZE](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/defines.h), [cpp/kernels/xqa/mha_sm90.cu · ctaNbQHeads, gemm0M](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- 학습에 쓰는 법: 배치 1 디코드처럼 행렬-벡터가 되는 어텐션은 같은 K/V 를 쓰는 쿼리들(GQA 헤드, 빔, 초안 토큰)을 M 축에 모아 행렬-행렬로 만들고 KV 를 한 번만 읽는다
- 함정: 그룹이 작으면 M=64 로 반올림하면서 낭비 — 투기 디코딩처럼 Q 길이가 작고 고정이면 SWAP AB(토큰을 M 축으로)로 바꿈

```
// nbQHeads / nbKHeads for MQA/GQA
#define HEAD_GRP_SIZE 8
inline constexpr uint32_t ctaNbValidQHeads = headGrpSize * beamWidth;
inline constexpr uint32_t ctaNbQHeads = roundUp(ctaNbValidQHeads, swapAB ? 8U : 64U);
inline constexpr uint32_t gemm0M = (swapAB ? gemm0CtaTileNbTokens : ctaNbQHeads);
```

