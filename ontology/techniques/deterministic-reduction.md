# 전역 합을 블록 1개로만 수행해 원자연산 순서 비결정성 제거(기울기 노름) (`deterministic-reduction`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/cuda_utils.cuh · global_sum_single_block_kernel / global_sum_deterministic](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [train_gpt2.cu · gpt2_calculate_grad_norm](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu)
- 학습에 쓰는 법: 재현성 디버깅이 필요한 학습은 축소를 2단(블록 부분합 → 단일 블록)으로 고정.
- 함정: 블록 1개라 큰 배열엔 느림 — 블록별 부분합을 먼저 만든 뒤 마지막 단계에만 쓴다.

