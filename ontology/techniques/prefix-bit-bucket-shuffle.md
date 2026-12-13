# Split sorting into a key-prefix-bit bucket shuffle then in-partition sort (no global comparisons) (`prefix-bit-bucket-shuffle`)

- Category: `preprocessing-reduction`
- Bottleneck: `network-bandwidth`, `preprocessing-cost`
- Repositories: 1

Also known as: Split sorting into two phases, bucket shuffle by key-prefix bits -> sort within partition (no global comparison)

## Cases

### [deepseek-ai/smallpond](../../analyses/deepseek-ai__smallpond.md)

- Evidence: [benchmarks/gray_sort_benchmark.py · generate_records (uint16_prefix buckets), sort_records](https://github.com/deepseek-ai/smallpond/blob/52ecc5e45535c7448f848bcb45b0da00d9484f81/benchmarks/gray_sort_benchmark.py)
- Effect: claim: 3.66 TiB/min; source: README.md; conditions: GraySort
- Use in training: Run dataset dedup, sort and shuffle preprocessing as independent per-partition jobs.

```
binary_prefix = pc.binary_slice(records, 0, 2).cast(arrow.binary())
reversed_prefix = pc.binary_reverse(binary_prefix).cast(arrow.binary(2))
uint16_prefix = reversed_prefix.view(arrow.uint16())
```

