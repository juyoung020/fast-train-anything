# 64바이트를 벡터 비교로 64비트 마스크화(eq('"'), eq('\\')), 구조 문자·공백은 하위 니블 16항 표 조회(/ 0x20 트릭) 로 분류 (`simd-bitmask-classification`)

- 분류: `simd-intrinsics`
- 병목: `branch-divergence`, `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: 64바이트를 벡터 비교로 64비트 마스크화(eq('"'), eq('\\')), 구조 문자·공백은 하위 니블 16항 표 조회(| 0x20 트릭) 로 분류

## 사례

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- 근거: [src/haswell.cpp · json_character_block::classify](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/haswell.cpp), [src/generic/stage1/json_string_scanner.h · json_string_scanner::next](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/generic/stage1/json_string_scanner.h)
- 학습에 쓰는 법: 텍스트·로그·CSV 전처리에서 바이트별 분기를 마스크 연산으로 대체
- 함정: | 0x20 때문에 제어문자 0C/1A 도 , : 로 오인 → 2단계에서 재검사(주석)

```
// If you use | 0x20 to turn [ and ] into { and }, the lower 4 bits of each character is unique.
// We exploit this, using a simd 4-bit lookup to tell us which character match against
const auto whitespace_table = simd8<uint8_t>::repeat_16(' ', 100, 100, 100, 17, 100, 113, 2, 100, '\t', '\n', 112, 100, '\r', 100, 100);
```

