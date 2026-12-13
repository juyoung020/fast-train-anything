# simdjson/simdjson

## Overview
A GB/s JSON parser. In a training pipeline it corresponds to the preprocessing stages of data loading and log parsing.

## Speed claims
| Claim | Source |
|---|---|
| twitter.json → struct 5.11 GB/s (RapidJSON 0.85) | README.md figure |
| NDJSON 6 GB/s, UTF-8 validation 14–45 GB/s | README.md |

## Techniques
1. **Bitmask classification** (`simd-bitmask-classification`): `src/haswell.cpp` `classify`: if [ ] → { } is formed with `| 0x20`, the lower 4 bits are unique → a single 16-entry table lookup.
2. **clmul prefix-xor** (`carryless-prefix-xor`):
```cpp
__m128i result = _mm_clmulepi64_si128(_mm_set_epi64x(0ULL, bitmask), all_ones, 0);
const uint64_t in_string = prefix_xor(quote) ^ prev_in_string;
prev_in_string = uint64_t(static_cast<int64_t>(in_string) >> 63);
```
3. **Two-stage index + ondemand** (`preprocess-two-stage-index`).
4. **Runtime implementation selection**.

## Use in training
If JSON/NDJSON dataset or trajectory-log loading is the data-loader bottleneck, use simdjson ondemand to parse only the needed fields.

## Sources
- https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/haswell.cpp
- https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/include/simdjson/haswell/bitmask.h
- https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/generic/stage1/json_string_scanner.h
