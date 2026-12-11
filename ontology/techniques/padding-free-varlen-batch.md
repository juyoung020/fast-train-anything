# 배치를 하나의 평탄 시퀀스로 이어붙이고 cu_seqlens 로 경계 전달 (`padding-free-varlen-batch`)

- 분류: `scheduling-batching`
- 병목: `activation-memory`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Padding-free](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 패킹과 달리 샘플을 자르지 않고 패딩만 제거
- 함정: DPO 리팩터 후 일시 비활성(경고 후 패딩으로 폴백)

