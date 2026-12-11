# 어텐션과 MLP 를 직렬 대신 병렬로 계산(같은 입력)해 커널·통신 융합 여지 확대 (`parallel-transformer-block`)

- 분류: `kernel-fusion`
- 병목: `communication`, `compute-bound`, `launch-overhead`
- 사용 저장소: 2개

다른 이름: 어텐션과 MLP 를 직렬 대신 병렬(같은 입력)로 → 입력 matmul 융합 / 어텐션과 MLP 를 직렬 대신 병렬로 계산(같은 입력)해 커널·통신 융합 여지 확대

## 사례

### [ref/bytedance](../../analyses/ref__bytedance.md)

- 근거: [https://arxiv.org/abs/2402.15627 · Parallel transformer block](https://github.com/ref/bytedance/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2402.15627)
- 효과: claim: MFU 47.7%→52.3%; source: https://arxiv.org/abs/2402.15627; conditions: 175B, 256 GPU 절제
- 학습에 쓰는 법: 사전학습 설계 단계에서 선택.
- 함정: 모델 구조 변경 — 품질 확인 필요

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2204.02311 · Section 2 Parallel Layers](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2204.02311)
- 효과: claim: roughly 15% faster training speed at large scales; source: https://arxiv.org/abs/2204.02311; conditions: 작은 모델은 약간 품질 저하
- 학습에 쓰는 법: 아키텍처 수준 융합

