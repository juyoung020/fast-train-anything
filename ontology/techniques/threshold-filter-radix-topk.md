# 임계 T 이하는 버리고 초과만 후보 버퍼에 append, 버퍼가 k+B2 를 넘으면 radix select 로 k 개로 줄이고 T 갱신 (`threshold-filter-radix-topk`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: 임계 T 이하는 버리고 초과만 후보 버퍼에 append, 버퍼가 k+B2 를 넘으면 radix select 로 k 개로 줄이고 T 갱신 — 입력은 정확히 한 번 연속 블록으로 읽고 추가 계산 기대값 O(k log(N/k)); 블록 순서를 무작위로 해 최악 입력 방지

## 사례

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- 근거: [docs/DeepSelect-deep-dive.md · DeepSelectTopk](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md), [csrc/cuda_kernels/v3/topk_select.cuh · TopkSelectKernelBF16Normal::topk_select_kernel_devfunc](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh)
- 효과: claim: torch.topk 대비 2~20배; source: README.md; conditions: bf16 topk=512
- 학습에 쓰는 법: 샘플링·희소 선택처럼 k ≪ N 인 top-k 는 전체 정렬 대신 임계 필터+작은 버퍼 압축으로 메모리 대역 한계까지.
- 함정: topk ≤ 4096, vocab < 2^23, 동점 시 접두 인덱스 보장 없음.
- 함정: sorted_index·return_value 켜면 느려짐(값 생략 시 약 10% 빠름).

```
for block in p:                       # random block permutation
    for j in range(lo, hi):
        if x[j] > topk_threshold: topk_candidate.append((x[j], j))
    if len(topk_candidate) >= k + B2:
        topk_candidate = RadixSelectTopK(topk_candidate, k)
        topk_threshold = min(v for v, _ in topk_candidate)
```

