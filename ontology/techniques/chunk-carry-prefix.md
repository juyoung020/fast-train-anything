# Split long sequences into chunks (kNThreads*kNItems) for block scans, carrying chunk-end prefixes in smem (prefix callback) (`chunk-carry-prefix`)

- Category: `kernel-structure`
- Bottleneck: `memory-capacity`, `memory-roundtrip`
- Repositories: 1

Also known as: Split a long sequence into chunks (kNThreads*kNItems), block-scan them and carry the chunk-end prefix value in smem (prefix callback)

## Cases

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- Evidence: [csrc/selective_scan/selective_scan_fwd_kernel.cuh · smem_running_prefix / SSMScanPrefixCallbackOp](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- Use in training: When one block is responsible for a whole sequence and carries only chunk-boundary state in smem, intermediate-state HBM writes are 0

```
constexpr int kChunkSize = kNThreads * kNItems;
for (int chunk = 0; chunk < params.n_chunks; ++chunk) {
  running_prefix = chunk > 0 && threadIdx.x % 32 == 0 ? smem_running_prefix[state_idx + r * MAX_DSTATE] : make_float2(1.f, 0.f);
```

