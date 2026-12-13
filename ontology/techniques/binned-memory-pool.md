# Device memory pool reusing freed blocks binned by exponent + top mantissa bits of size (`binned-memory-pool`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `memory-capacity`
- Repositories: 1

Also known as: Device memory pool reusing freed blocks binned by exponent + top bits (mantissa) of size

## Cases

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- Evidence: [src/mempool.hpp · memory_pool::bin_number, alloc_size](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/src/mempool.hpp), [pyopencl/tools.py · MemoryPool, ImmediateAllocator](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/tools.py)
- Use in training: Reuse temp buffers whose size changes each time (variable-length episodes) without allocation API calls
- Pitfalls: Rounding up to bin boundaries causes internal fragmentation (up to 1/2^leading_bits)

```
signed l = static_cast<signed>(bitlog2(size));
size_type shifted = signed_right_shift(size, l-signed(m_leading_bits_in_bin_id));
size_type chopped = shifted & mantissa_mask();
return (l << m_leading_bits_in_bin_id) | chopped;
```

