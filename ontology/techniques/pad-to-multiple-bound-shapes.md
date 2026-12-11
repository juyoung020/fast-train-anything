# 시퀀스 길이를 128 배수로 패딩해 커널·캐시 형상 수 제한 (`pad-to-multiple-bound-shapes`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Padding sequences to a multiple / cuDNN attention on H100 and B200 GPUs](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 가변 길이 입력에서 형상 폭발(컴파일·cuDNN 계획 캐시)을 막는다
- 함정: H100·B200 cuDNN SDPA 는 새 길이마다 호스트 메모리 수 MB 를 영구 보관(pytorch#202607) → 길이 종류를 묶어야 함

