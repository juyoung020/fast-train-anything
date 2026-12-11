# deepseek-ai/deepseek-recipe
API(Chat Completions/Responses/Messages) ↔ 대화 ↔ 프롬프트 ↔ 토큰을 Rust 로.
- **segment-parallel-tokenization**: 렌더링 때 특수 토큰 바이트 구간 기록 → 평문 구간들을 added vocab 제거 토크나이저로 `encode_batch_fast` 병렬, 특수 토큰은 ID 직접. 긴 입력 지연 감소 + 특수 토큰 주입 방지.
- **incremental-kmp-stream-parse**(DeepInfer QA): 청크 경계 넘는 구분자 증분 KMP, UTF-8 미완 버퍼, 도구 인자 JSON 조각 즉시 방출.
출처: https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe-encoding/src/tokenizer.rs
