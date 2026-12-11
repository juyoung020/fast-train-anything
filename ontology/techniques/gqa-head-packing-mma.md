# 디코드 어텐션에서 K/V 헤드 하나를 공유하는 Q 헤드 묶음(GQA 그룹)을 MMA 의 M 축으로 쌓아 텐서코어 사용 (`gqa-head-packing-mma`)

- 분류: `attention-kernels`
- 병목: `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

