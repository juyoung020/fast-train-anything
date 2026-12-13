# deepseek-ai/deepseek-recipe
API (Chat Completions/Responses/Messages) ↔ conversation ↔ prompt ↔ tokens, in Rust.
- **segment-parallel-tokenization**: at rendering time, record the byte ranges of special tokens → plain-text segments are processed in parallel with `encode_batch_fast` by a tokenizer with added vocab removed, and special tokens use IDs directly. Reduces latency for long inputs + prevents special-token injection.
- **incremental-kmp-stream-parse** (DeepInfer QA): incremental KMP for delimiters crossing chunk boundaries, a UTF-8 incomplete buffer, and immediate emission of tool-argument JSON fragments.
Source: https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe-encoding/src/tokenizer.rs
