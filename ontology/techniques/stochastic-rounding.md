# When writing FP32-computed updates into BF16 weights, stochastic rounding by comparing the low 16 bits with uniform noise (no FP32 master weights) (`stochastic-rounding`)

- Category: `low-precision-training`
- Bottleneck: `memory-capacity`, `numerical-drift`, `optimizer-state-memory`
- Repositories: 3

Also known as: Stochastic rounding of FP4 gradient quantization with Philox random bits - removes rounding bias / Stochastic rounding when casting FP32 updates to BF16 params by comparing the low 16 bits against a hash random number / When writing an update computed in FP32 into BF16 weights, do stochastic rounding by comparing the lower 16 bits with a uniform random number (skipping FP32 master weights)

## Cases

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/common/cast/nvfp4/core_nvfp4.cuh · get_rbits](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/core_nvfp4.cuh)
- Use in training: Prevents small updates from vanishing through rounding in low-precision gradient and optimizer-state updates
- Pitfalls: Reduce cost by lowering the Philox round count via a build constant (NVTE_BUILD_NUM_PHILOX_ROUNDS) - traded against random-number quality
- Pitfalls: One uint4 yields 4 random numbers that are reused in turn (rnd_idx)

```
__device__ __forceinline__ uint32_t get_rbits(
    transformer_engine::curanddx::detail::philox4x32_native_state<NVTE_BUILD_NUM_PHILOX_ROUNDS> ...
const uint32_t *const rbits_arr = reinterpret_cast<uint32_t *>(&random_uint4);
const uint32_t rbits = rbits_arr[rnd_idx++];
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/cuda_utils.cuh · stochastic_rounding / SquirrelNoise5](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [llmc/adamw.cuh · adamw_update](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh)
- Use in training: Prevents small updates from vanishing to rounding when keeping only BF16 params without an FP32 master (memory-saving low-precision training).
- Pitfalls: init_from_master must use the same block size (512) as adamw for the RNG to match (comment).
- Pitfalls: FP16 path not implemented (todo) — plain cast.

```
unsigned int random = Get2dNoiseUint(threadIdx.x, blockIdx.x * blockDim.x + blockIdx.y, seed);
unsigned int threshold = random & 0xFFFF;
unsigned int float_bits = __float_as_uint(in);
unsigned int rounded_bits = float_bits & 0x0000FFFF;
float_bits = (rounded_bits > threshold) ? (float_bits | 0xFFFF) : (float_bits & ~0xFFFF);
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/optim/quant_utils.py · _fp32_to_bf16_sr](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/quant_utils.py)
- Use in training: In pure BF16 training, keep small updates from vanishing and remove the FP32 master-copy memory
- Pitfalls: No uint16 arithmetic, so computed in int32

```
# For stochastic rounding, we round away from zero with the probability of
# [a15, ..., a0] / 2^16, where the bit pattern [a15, ..., a0] is interpreted as uint16
rand_16bit = torch.randint(0, 1 << 16, x_f32.shape, device=x_f32.device, dtype=torch.int32)
```

