# float4 global<->tile copies only when last-axis bytes are a multiple of 16, address 16B-aligned and strides aligned (runtime check; compile-time with aligned=True) (`vectorized-128bit-loads`)

- Category: `memory-layout`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`, `uncoalesced-access`
- Repositories: 8

Also known as: Copy global<->tile with float4 only when the last-axis bytes are a multiple of 16, the address is 16B aligned and strides are aligned (runtime check, compile-time check with aligned=True) / Handle only the misaligned head part in scalar and load the rest as 128-bit vectors / Reinterpret SGEMV rows as float4 and load 4 elements at a time / TV layout gives each thread 128 contiguous bits (4 FP32 / 8 BF16) + cp.async GMEM->SMEM then registers / The Coalesce pass automatically picks 128-bit-per-thread vectorization from axis information (contiguity, divisibility) / dtype-agnostic 128-bit (int4) packed struct to force LDG.128/STS.128 / float4 (128-bit) vector loads and stores with transposed storage of the A tile / int4/float4 128-bit loads/stores + transposing the A tile in smem to enable LDS.128

## Cases

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- Evidence: [media/2025-07-10-membound-sol.md · copy_atom_load_X_async (num_bits_per_copy=128)](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- Use in training: 128-bit coalesced loads are the first requirement for memory-bound kernels

```
copy_atom_load_X_async = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), gX.element_type, num_bits_per_copy=128)
```

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- Evidence: [matvec/kernels/vectorized_4.cu · reinterpret_cast<float4*>(matd + bid * N)](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/matvec/kernels/vectorized_4.cu)
- Use in training: Batch-1 policy inference (GEMV) up to the bandwidth limit
- Pitfalls: Tail handling needed when N is not a multiple of 4

```
float4* mat_row = reinterpret_cast<float4*>(matd + bid * N);
float4* vec = reinterpret_cast<float4*>(vecd);
for (int col = tid; col < n_float4s; col += blockDim.x) { float4 matval = mat_row[col]; ... }
```

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/native/tile.h · tile_vectorized_check_t::tile_can_vectorize](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile.h)
- Use in training: Pad the last axis of observation/state arrays to a multiple of 16 bytes to take the vector-load path
- Pitfalls: vec3 last_dim=3 is 36B, so the last float4 reads past the end -> rejected (comment example)
- Pitfalls: Unaligned 128-bit loads are undefined behavior

```
static constexpr bool size_aligned = last_dim_bytes % (int)sizeof(float4) == 0;
ok = ok && (reinterpret_cast<uint64_t>(global128) % sizeof(float4) == 0);
ok = ok && (global.data.strides[d] % sizeof(float4) == 0);
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/cuda_utils.cuh · Packed128 / load128 / store128 (x128, f128)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh)
- Use in training: Make elementwise kernels (optimizer, activations, norms, observation normalization) read/write 8 BF16 values per instruction to hit the bandwidth ceiling.
- Pitfalls: Addresses must be 16-byte aligned (matmul_cublaslt also checks alignment and fails otherwise).
- Pitfalls: The tail (V not a multiple of x128::size) needs a separate boundary loop so the main loop can drop bounds checks.

```
template<class ElementType>
struct alignas(16) Packed128 { ...
    static constexpr const size_t size = sizeof(int4) / sizeof(ElementType);
    ElementType payload[size]; };
__device__ Packed128<E> load128(const E* a) {
    return Packed128<E>{*reinterpret_cast<const int4*>(a)}; }
```

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- Evidence: [src/05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu · load_data_to_shared_memory_transposed_vectorized](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu), [https://siboehm.com/articles/22/CUDA-MMM · Kernel 6: Vectorize SMEM and GMEM Accesses](https://siboehm.com/articles/22/CUDA-MMM)
- Effect: claim: V05 11.1 → V05 vectorized 19.7 TFLOPS; source: README.md; conditions: RTX 3090 FP32
- Use in training: Group observation/state vector I/O into 16-byte units to cut instruction count to 1/4
- Pitfalls: In V02/V03 vectorization was actually slower (2.66->1.91, 8.91->4.05) — counterproductive when thread tiles are small
- Pitfalls: reinterpret_cast needed because the compiler cannot prove alignment

```
*reinterpret_cast<int4*>(&register_values[r][v * NUM_VECTOR_UNITS]) =
    *reinterpret_cast<int4 const*>(&thread_block_tile[row + v * NUM_VECTOR_UNITS]);
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- Evidence: [src/kernels/6_kernel_vectorize.cuh · sgemmVectorize](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/6_kernel_vectorize.cuh), [src/kernels/10_kernel_warptiling.cuh · wt::loadFromGmem](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh)
- Effect: claim: Kernel 6 vectorization 18237.3 GFLOP/s (kernel 5 15971.7); source: README.md; conditions: A6000
- Use in training: Allocate observation and state buffers 16-byte aligned and read with float4 to cut LDG instruction count to 1/4
- Pitfalls: Undefined behavior if the pointer is not 16-byte aligned - assumes the row lengths (K, N) are multiples of 4

```
const float4 tmp = reinterpret_cast<const float4 *>(&A[(innerRowA + offset) * K + innerColA * 4])[0];
As[(innerColA * 4 + 0) * BM + innerRowA + offset] = tmp.x;   // transpose into shared memory -> contiguous on read
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [lib/Dialect/TritonGPU/Transforms/Coalesce.cpp · maxVectorSize = 128 / bitwidth](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp), [python/tutorials/03-matrix-multiplication.py · tl.multiple_of / tl.max_contiguous](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/03-matrix-multiplication.py)
- Use in training: Pad tensor sizes to multiples of 16 so Triton picks vector loads
- Pitfalls: If the compiler does not know pointer alignment and strides are multiples of 16, it falls back to scalar loads - depends on tl.multiple_of hints or specialization of integer arguments to multiples of 16

```
int maxVectorSize = 128 / getIntOrFloatOrPtrBitWidth(type.getElementType());
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/layernorm_kernels.cu · rms_norm_kernel (vectorize_read_with_alignment)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/layernorm_kernels.cu), [csrc/cuda_vec_utils.cuh · vec_n_t](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/cuda_vec_utils.cuh)
- Use in training: Write elementwise kernels such as normalization and activation with vector loads, fp32 accumulation and CUB block reduction
- Pitfalls: Accumulate in fp32 (even if the input is bf16) - otherwise variance computation collapses

```
vllm::vectorize_read_with_alignment<VEC_SIZE>(
    input_row, hidden_size, threadIdx.x, blockDim.x, vec_op, scalar_op);
using BlockReduce = cub::BlockReduce<float, 1024>;
variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);
```

