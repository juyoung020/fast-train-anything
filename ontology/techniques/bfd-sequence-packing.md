# Best-Fit Decreasing 빈 패킹으로 여러 시퀀스를 한 행에(넘치면 분할) (`bfd-sequence-packing`)

- 분류: `data-pipeline`
- 병목: `activation-memory`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Packing (bfd, bfd_split, wrapped)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md), [trl/data_utils.py · pack_dataset](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/data_utils.py)
- 학습에 쓰는 법: 길이가 제각각인 시퀀스를 max_length 행에 꽉 채워 패딩 연산을 없앤다
- 함정: wrapped(이어붙이고 자르기)는 패딩 최소지만 예제 연속성이 끊겨 성능 저하(Qwen3-Coder-Next 보고서 인용)
- 함정: FlashAttention 계열(가변 길이 cu_seqlens)에서만 샘플 간 주의 누수 없음

