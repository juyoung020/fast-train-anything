# 수학·코드 RL 은 공존 동기, agentic(SWE) RL 은 분리 비동기로 과제별 배치 모드 선택 (`colocated-sync-vs-disaggregated-async`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [ref/zhipu](../../analyses/ref__zhipu.md)

- 근거: [https://arxiv.org/abs/2508.06471 · slime](https://github.com/ref/zhipu/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2508.06471)
- 학습에 쓰는 법: 환경 지연이 긴 과제만 비동기로.

