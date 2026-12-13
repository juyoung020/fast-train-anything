# Guess next tokens by n-gram matches in context and cache without a draft model (prompt lookup) (`ngram-prompt-lookup-draft`)

- Category: `speculative-decoding`
- Bottleneck: `latency-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Guess upcoming tokens by n-gram matches in existing context/cache without a draft model (prompt lookup)

## Cases

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [common/speculative.cpp · common_speculative_type_from_name_map (ngram-simple, ngram-map-k, ngram-cache)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/common/speculative.cpp)
- Use in training: For rollouts that repeat input, like code or math solutions, cut decode steps with n-gram guessing without an extra model
- Pitfalls: For low-repetition generation the acceptance rate is low and only verification cost remains

```
{"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
{"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
{"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
```

