# Compute trellis codebook values in 3 instructions via integer-multiply hash + LOP3 (fp16 bit pattern) or dp4a byte sum instead of a memory table (`computed-codebook-decode`)

- Category: `quantization`
- Bottleneck: `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Compute trellis-quantization codebook values within 3 instructions using an integer-multiply hash + LOP3 (fp16 bit pattern) or a dp4a byte sum instead of a memory table

## Cases

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- Evidence: [exllamav3/exllamav3_ext/quant/codebook.cuh · decode_3inst, decode_mul1_product_2, EXL3_CB_LOP3](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/quant/codebook.cuh)
- Use in training: For kernels with many table lookups (codebooks, interpolation tables), check whether the table can be replaced by a formula - use ALU instead of memory
- Pitfalls: The best instruction flips with compiler and generation - a comment says forced MAD was faster on sm_86 before but a plain multiply is about 4% faster on CUDA 13.2 (left as a hook)
- Pitfalls: vabsdiff4 is emulated on Blackwell so it was replaced with dp4a (bit-identity confirmed)

```
// Turns a 16-bit codebook index product into fp16 bit patterns: (x & 0x8fff8fff) ^ 0x3b603b60
#define EXL3_CB_LOP3(x) asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x))
x *= 0x83DCD12Du;
uint32_t sum = __dp4a(x, 0x01010101u, acc);   // acc = 0x6400 -> 1024.0
return __hfma(h.as_half, k_inv_h, k_bias_h);
```

