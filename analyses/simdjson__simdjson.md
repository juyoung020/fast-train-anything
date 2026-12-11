# simdjson/simdjson

## 개요
GB/s JSON 파서. 학습 파이프라인에선 데이터 로딩·로그 파싱 전처리 단계에 해당.

## 속도 주장
| 주장 | 출처 |
|---|---|
| twitter.json → 구조체 5.11 GB/s (RapidJSON 0.85) | README.md 그림 |
| NDJSON 6 GB/s, UTF-8 검증 14–45 GB/s | README.md |

## 기법
1. **비트마스크 분류** (`simd-bitmask-classification`) — `src/haswell.cpp` `classify`: `| 0x20` 로 [ ] → { } 를 만들면 하위 4비트가 유일 → 16항 표 조회 한 번.
2. **clmul prefix-xor** (`carryless-prefix-xor`):
```cpp
__m128i result = _mm_clmulepi64_si128(_mm_set_epi64x(0ULL, bitmask), all_ones, 0);
const uint64_t in_string = prefix_xor(quote) ^ prev_in_string;
prev_in_string = uint64_t(static_cast<int64_t>(in_string) >> 63);
```
3. **2단계 색인 + ondemand** (`preprocess-two-stage-index`).
4. **런타임 구현 선택**.

## 학습에 쓰는 법
JSON/NDJSON 데이터셋·궤적 로그 로딩이 데이터로더 병목이면 simdjson ondemand 로 필요한 필드만.

## 출처
- https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/haswell.cpp
- https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/include/simdjson/haswell/bitmask.h
- https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/generic/stage1/json_string_scanner.h
