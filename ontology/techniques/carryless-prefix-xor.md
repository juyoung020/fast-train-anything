# 따옴표 마스크에 clmul(전부 1 과 캐리리스 곱) = prefix-xor 로 '문자열 내부' 비트를 한 명령에, 블록 간 상태는 산술 시프트로 전달 (`carryless-prefix-xor`)

- 분류: `divergence`
- 병목: `branch-divergence`
- 사용 저장소: 1개

## 사례

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- 근거: [include/simdjson/haswell/bitmask.h · prefix_xor](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/include/simdjson/haswell/bitmask.h), [include/simdjson/arm64/bitmask.h · prefix_xor (vmull_p64)](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/include/simdjson/arm64/bitmask.h)
- 학습에 쓰는 법: 구간 표시(괄호·따옴표 내부 등) 를 비트마스크 누적 xor 로 분기 없이

```
__m128i all_ones = _mm_set1_epi8('\xFF');
__m128i result = _mm_clmulepi64_si128(_mm_set_epi64x(0ULL, bitmask), all_ones, 0);
...
const uint64_t in_string = prefix_xor(quote) ^ prev_in_string;
prev_in_string = uint64_t(static_cast<int64_t>(in_string) >> 63);
```

