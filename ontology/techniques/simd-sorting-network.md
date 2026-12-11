# 분할: 비교 마스크 k 로 mask_compressstoreu 두 번 — ~k 레인은 왼쪽 저장 위치, k 레인은 오른쪽 저장 위치(right + numlanes - popcnt(k)) 에 압축 저장, 128 미만은 레지스터 bitonic 망 (`simd-sorting-network`)

- 분류: `simd-intrinsics`
- 병목: `branch-divergence`, `instruction-throughput`
- 사용 저장소: 2개

다른 이름: VQSort — 벡터 레지스터 안 정렬망(sorting_networks-inl.h) + SIMD 분할로 정렬 / 분할: 비교 마스크 k 로 mask_compressstoreu 두 번 — ~k 레인은 왼쪽 저장 위치, k 레인은 오른쪽 저장 위치(right + numlanes - popcnt(k)) 에 압축 저장, 128 미만은 레지스터 bitonic 망

## 사례

### [google/highway](../../analyses/google__highway.md)

- 근거: [hwy/contrib/sort/sorting_networks-inl.h · 정렬망](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/sort/sorting_networks-inl.h), [hwy/contrib/sort/vqsort-inl.h · VQSort](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/sort/vqsort-inl.h)
- 효과: claim: std::sort 의 약 10배; source: hwy/contrib/sort/README.md; conditions: 2022-06-07, 큰 배열, 내장 타입
- 학습에 쓰는 법: 우선순위 리플레이·top-k·중앙값 계산의 정렬을 SIMD 정렬로
- 함정: 작은 배열은 정렬망 고정 비용이 큼

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- 근거: [src/xss-common-qsort.h · avx512_double_compressstore / partition_vec](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-common-qsort.h), [src/xss-reg-networks.hpp · 레지스터 정렬망](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-reg-networks.hpp)
- 학습에 쓰는 법: 우선순위 리플레이·top-k·백분위 계산 정렬을 분기 없는 SIMD 분할로
- 함정: AVX2 에는 compressstore 가 없어 avx2-emu-funcs.hpp 로 에뮬레이션(표 기반 permute)
- 함정: 분할 중 최소·최대 벡터를 같이 갱신해 다음 재귀의 피벗·종료 판단에 사용

```
int amount_ge_pivot = _mm_popcnt_u32((int)k);
vtype::mask_compressstoreu(left_addr, vtype::knot_opmask(k), reg);
vtype::mask_compressstoreu(right_addr + vtype::numlanes - amount_ge_pivot, k, reg);
return amount_ge_pivot;
```

