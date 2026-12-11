# 분할 루프를 num_unroll 개 벡터 단위로 언롤(양 끝에서 num_unroll 벡터씩 미리 적재해 저장 공간 확보) (`multi-accumulator-unroll`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 2개

다른 이름: 독립 누산기 4개로 4배 언롤해 FMA 지연(포트 2 × 지연 4) 을 숨김 / 분할 루프를 num_unroll 개 벡터 단위로 언롤(양 끝에서 num_unroll 벡터씩 미리 적재해 저장 공간 확보)

## 사례

### [google/highway](../../analyses/google__highway.md)

- 근거: [hwy/contrib/dot/dot-inl.h · Dot::Compute](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/dot/dot-inl.h)
- 학습에 쓰는 법: 보상·관측 정규화의 내적·합 리덕션은 누산기 4개 언롤로 지연 대기 제거
- 함정: 비정렬 포인터는 L1 로드 포트 2개를 한 사이클 점유 — 누산기를 8개로 늘려도 이득 없음
- 함정: SVE/RVV 는 크기 없는 벡터 타입이라 벡터 배열 불가 → 이름 붙인 변수로 언롤
- 함정: 누산 순서가 바뀌어 스칼라와 비트 단위 결과 다름

```
// Compiler doesn't make independent sum* accumulators, so unroll manually.
// 2 FMA ports * 4 cycle latency = up to 8 in-flight, but that is excessive
// for unaligned inputs (each unaligned pointer halves the throughput
// because it occupies both L1 load ports for a cycle). We cannot have
// arrays of vectors on RVV/SVE, so always unroll 4x.
sum0 = MulAdd(a0, b0, sum0); ... sum3 = MulAdd(a3, b3, sum3);
```

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- 근거: [src/xss-common-qsort.h · partition_unrolled (num_unroll, vec_left/vec_right)](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-common-qsort.h)
- 학습에 쓰는 법: 메모리 내 제자리 분할에서 독립 벡터 여러 개를 동시에 처리
- 함정: right - left < 3*num_unroll*numlanes 이면 언롤 안 한 판으로

