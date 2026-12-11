# Parallel Folding — 어텐션과 MoE 층에 서로 다른 병렬 설정(예 어텐션 TP4, MoE ETP1·큰 EP) (`moe-parallel-folding`)

- 분류: `parallelism-model`
- 병목: `communication`
- 사용 저장소: 1개

## 사례

### [ref/nvidia](../../analyses/ref__nvidia.md)

- 근거: [https://arxiv.org/abs/2603.07685 · Parallel Folding](https://github.com/ref/nvidia/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2603.07685)
- 효과: claim: EP all-to-all 비중 30-40%→5% 미만(겹치기 포함), 전문가 통신 겹침 93%; source: https://arxiv.org/html/2603.07685v2; conditions: DeepSeek-V3 H100
- 학습에 쓰는 법: MoE 와 dense 부분의 최적 병렬화를 분리.
- 함정: DeepEP 겹치기는 GPU당 SM 20개 사용, GEMM 효율 ~20% 손해

