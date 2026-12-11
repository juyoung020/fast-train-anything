# intel/x86-simd-sort

## 개요
NumPy 정렬 백엔드. AVX-512 compressstore 분할 + 레지스터 bitonic 망.

## 속도 주장
| 주장 | 출처 |
|---|---|
| OpenMP 병렬로 최대 3배 | README.md (기본 꺼짐) |

## 기법
1. **compressstore 분할** (`simd-sorting-network`) — `src/xss-common-qsort.h`:
```cpp
int amount_ge_pivot = _mm_popcnt_u32((int)k);
vtype::mask_compressstoreu(left_addr, vtype::knot_opmask(k), reg);
vtype::mask_compressstoreu(right_addr + vtype::numlanes - amount_ge_pivot, k, reg);
```
비교 마스크 하나로 두 방향 압축 저장, 분기 0. 128 미만은 `xss-reg-networks.hpp` bitonic. AVX2 는 compressstore 에뮬레이션.
2. **언롤 분할** (`multi-accumulator-unroll`) — num_unroll 벡터를 양 끝에서 선적재.
3. **CPUID 디스패치** — `lib/x86simdsort.cpp`, `XSS_DISABLE_AVX512`.
4. **OpenMP 임계** (`thread-oversubscription-guard`).

## 학습에 쓰는 법
우선순위 리플레이 샘플링, top-k, 중앙값·백분위(보상 정규화) 정렬.

## 출처
- https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-common-qsort.h
- https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/README.md
