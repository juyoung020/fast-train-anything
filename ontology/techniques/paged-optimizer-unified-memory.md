# Optimizer state in cudaMallocManaged unified memory, prefetched on demand (`paged-optimizer-unified-memory`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `pcie-transfer`
- Repositories: 1

Also known as: Place optimizer states in cudaMallocManaged unified memory and prefetch as needed

## Cases

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- Evidence: [bitsandbytes/functional.py · get_paged](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/functional.py), [bitsandbytes/functional.py · GlobalPageManager.prefetch_all](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/functional.py)
- Use in training: Absorb occasional OOM spikes in long-sequence batches by evicting optimizer state
- Pitfalls: Evicted to CPU only during memory spikes, otherwise resident on GPU — if constantly short, PCIe round trips make it very slow

```
managed_ptr = lib.cget_managed_ptr(ct.c_size_t(num_bytes))
out = torch.frombuffer(new_array, dtype=dtype, count=prod(shape)).view(shape)
out.is_paged = True
# assume the first added, will be the ones that are used first, so swap them in last
for t in self.paged_tensors[::-1]:
    prefetch_tensor(t, to_cpu)
```

