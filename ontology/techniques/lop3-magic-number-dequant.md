# uint8->fp16 by attaching 0x64 exponent byte with __byte_perm and subtracting 1024 (`lop3-magic-number-dequant`)

- Category: `quantization`
- Bottleneck: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 4

Also known as: Convert int4/int8 -> fp16/bf16 in a few instructions with LOP3, PRMT and exponent-bit magic numbers / INT4→FP16 dequant inside registers with lop3 + exponent magic number (0x6400) / On GPU, unpack 16 int2 to int8 with lop3 (0x03030303 mask), subtract the -2 zero point with __vsubss4, and do the INT8 dot product with __dp4a / uint8→fp16 attaches the 0x64 exponent byte via __byte_perm and subtracts 1024; uint8→fp32 uses the 0x47 (32768) magic; int4 uses lop3

## Cases

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/marlin_cuda_kernel.cu · dequant](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu), [marlin/marlin_cuda_kernel.cu · lop3](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- Use in training: In low-bit-weight rollout policy inference or QLoRA forward, cut dequant to 2-3 instructions without integer-conversion instructions
- Pitfalls: compiler sometimes fails to fuse (a & b) | c into one LOP3, so forced via inline PTX
- Pitfalls: symmetric zero point (-8) is folded into SUB/ADD constants, so asymmetric quantization needs different constants

```
const int LO = 0x000f000f; const int HI = 0x00f000f0; const int EX = 0x64006400;
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
// We want signed int4 outputs, hence we fuse the `-8` symmetric zero point directly into `SUB` and `ADD`.
const int SUB = 0x64086408; const int MUL = 0x2c002c00; const int ADD = 0xd480d480;
frag_b[0] = __hsub2(lo, SUB); frag_b[1] = __hfma2(hi, MUL, ADD);
```

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- Evidence: [src/turbomind/kernels/attention/quantization.h · ConvertKvCache (f16_magic, f32_magic)](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/quantization.h)
- Use in training: Integer→float conversion with one PRMT + one subtract

```
static constexpr uint32_t f16_magic = 0x64000000;
// (1 + x/2^10) * 2^(e-15) -> e-15=10 -> e=25=16+8+1 -> 01100100b -> 0x64
dst[0] = __byte_perm((uint32_t&)src, f16_magic, 0x7170);
dst[1] = __byte_perm((uint32_t&)src, f16_magic, 0x7372);
```

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- Evidence: [gpu/bitnet_kernels/bitnet_kernels.h · decode_i2s_to_i8s / ladder_int8xint2_kernel](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/bitnet_kernels/bitnet_kernels.h)
- Use in training: GEMV with only the integer path (dp4a) for low-bit policy inference on GPU
- Pitfalls: Weights are pre-shuffled in {e0,e4,e8,e12,...} order (pack_weight.py) so lop3 puts 4 at a time on byte boundaries
- Pitfalls: Per-shape template instances are hard-coded (the if chain in bitlinear_int8xint2) - new models need additions

```
static constexpr uint immLut = (0xf0 & 0xcc) | 0xaa;
static constexpr uint BOTTOM_MASK = 0x03030303;
i8s[i] = __vsubss4(i8s[i], 0x02020202);
in_thread_C_local[0] = __dp4a(*(int *)&A_local[...], *(int *)&B_decode_local[...], in_thread_C_local[0]);
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/quantization/marlin/dequant.h · dequant<half2, kU4B8, false>](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/dequant.h)
- Use in training: In quantized policy inference (rollouts), do integer-to-float conversion with bit operations so dequantization does not eat memory bandwidth
- Pitfalls: The symmetric zero point (-8) must be folded into the SUB and ADD constants to avoid extra instructions
- Pitfalls: Weights must be repacked in interleaved order in advance so 4 values come straight out of one register

```
const int LO = 0x000f000f; const int HI = 0x00f000f0;
const int EX = 0x64006400;
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
const int SUB = 0x64086408; const int MUL = 0x2c002c00; const int ADD = 0xd480d480;
frag_b[0] = __hsub2(lo, SUB);
frag_b[1] = __hfma2(hi, MUL, ADD);
```

