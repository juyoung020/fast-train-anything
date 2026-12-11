# 체크포인트 중 어텐션 출력만 저장하고 나머지 재계산 (`selective-activation-checkpoint`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Selective activation checkpointing](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 긴 문맥에서 가장 비싼 어텐션 재계산만 피해 체크포인트 감속 대부분을 회수(층당 hidden 크기 텐서 1개 추가)
- 함정: 비재진입(non-reentrant) 체크포인트 강제

