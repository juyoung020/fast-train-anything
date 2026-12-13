# Drop values at or below threshold T, append the rest to a candidate buffer; when it exceeds k+B2, radix select down to k and update T (`threshold-filter-radix-topk`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `memory-bandwidth`
- Repositories: 1

Also known as: Drop values at or below threshold T and append only those above to a candidate buffer; when it exceeds k+B2, radix-select down to k and update T — input read exactly once in contiguous blocks, expected extra work O(k log(N/k)); random block order prevents worst-case inputs

## Cases

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- Evidence: [docs/DeepSelect-deep-dive.md · DeepSelectTopk](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md), [csrc/cuda_kernels/v3/topk_select.cuh · TopkSelectKernelBF16Normal::topk_select_kernel_devfunc](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh)
- Effect: claim: 2-20x vs torch.topk; source: README.md; conditions: bf16 topk=512
- Use in training: For top-k with k << N like sampling and sparse selection, use threshold filtering + small-buffer compaction instead of a full sort to reach the memory-bandwidth limit.
- Pitfalls: topk <= 4096, vocab < 2^23, no prefix-index guarantee on ties.
- Pitfalls: Enabling sorted_index/return_value is slower (~10% faster when values omitted).

```
for block in p:                       # random block permutation
    for j in range(lo, hi):
        if x[j] > topk_threshold: topk_candidate.append((x[j], j))
    if len(topk_candidate) >= k + B2:
        topk_candidate = RadixSelectTopK(topk_candidate, k)
        topk_threshold = min(v for v, _ in topk_candidate)
```

