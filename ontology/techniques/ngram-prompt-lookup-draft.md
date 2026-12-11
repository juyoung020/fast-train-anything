# 초안 모델 없이 지금까지의 문맥·캐시에서 n-gram 일치로 다음 토큰들을 추측(prompt lookup) (`ngram-prompt-lookup-draft`)

- 분류: `speculative-decoding`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [common/speculative.cpp · common_speculative_type_from_name_map (ngram-simple, ngram-map-k, ngram-cache)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/common/speculative.cpp)
- 학습에 쓰는 법: 코드·수학 풀이처럼 입력을 되풀이하는 롤아웃은 추가 모델 없이 n-gram 추측으로 디코드 스텝을 줄인다
- 함정: 반복이 적은 생성에서는 수락률이 낮아 검증 비용만 든다

```
{"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
{"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
{"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
```

