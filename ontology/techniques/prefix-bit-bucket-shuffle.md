# 정렬을 키 접두 비트로 버킷 셔플 → 파티션 안 정렬 2단계로 나눔(전역 비교 없음) (`prefix-bit-bucket-shuffle`)

- 분류: `preprocessing-reduction`
- 병목: `network-bandwidth`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/smallpond](../../analyses/deepseek-ai__smallpond.md)

- 근거: [benchmarks/gray_sort_benchmark.py · generate_records (uint16_prefix buckets), sort_records](https://github.com/deepseek-ai/smallpond/blob/52ecc5e45535c7448f848bcb45b0da00d9484f81/benchmarks/gray_sort_benchmark.py)
- 효과: claim: 3.66 TiB/min; source: README.md; conditions: GraySort
- 학습에 쓰는 법: 데이터셋 중복 제거·정렬·셔플 전처리를 파티션별 독립 작업으로.

```
binary_prefix = pc.binary_slice(records, 0, 2).cast(arrow.binary())
reversed_prefix = pc.binary_reverse(binary_prefix).cast(arrow.binary(2))
uint16_prefix = reversed_prefix.view(arrow.uint16())
```

