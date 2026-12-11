# 선형 어텐션 시퀀스 병렬의 직렬 send-recv 사슬을 로컬 KV 상태 계산 + AllGather 로 교체, varlen ring attention 으로 패딩 제거 (`lasp-plus-allgather-kv-state`)

- 분류: `parallelism-model`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [ref/minimax](../../analyses/ref__minimax.md)

- 근거: [https://arxiv.org/abs/2501.08313 · LASP+ / Varlen Ring Attention](https://github.com/ref/minimax/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2501.08313)
- 학습에 쓰는 법: 1M 문맥 학습.
- 함정: varlen LASP+ 는 입력을 256 블록에 패딩

