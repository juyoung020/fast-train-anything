# XOR low shared-memory index bits with row bits (128B line, 128-bit vectors) to remove bank conflicts; rows shorter than 128B swap every N rows (`smem-swizzle-bank-conflict`)

- Category: `memory-layout`
- Bottleneck: `instruction-throughput`, `latency-bound`, `memory-bandwidth`
- Repositories: 9

Also known as: 128-bit-granular permuted smem — offset = i*stride + (j ^ (i % 8)) (128B mode) / CuTe Swizzle<B,M,S> - bank-conflict-free shared-memory layout by XOR on address bits / Permute (XOR) the 16B chunk position per smem row to eliminate ldmatrix bank conflicts (WMMA uses padding) / Remove bank conflicts with shared-memory padding and linearization (swizzle) / Scramble shared-memory indices by XOR with the row number so 16B block reads and writes both have 0 bank conflicts / Shared tile st auto-selects 32/64/128B swizzle by row byte size / XOR low shared-memory index bits with row index bits (per 128B line, 128-bit vectors) to remove bank conflicts; rows shorter than 128B switch every N rows / XOR the 16B column index with the low 3 bits of the row index (swizzle_better) — faster than padding / XOR-based shared memory address swizzle removes ldmatrix read/write bank conflicts; transformed addresses precomputed

## Cases

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- Evidence: [src/mma/mma_async_stage3.cu · A_smem_lane_addr (CHUNK_COPY_LINE_LANES, SMEM_BANK_ROWS permutation)](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu), [src/wmma/wmma_padding.cu · padding variant](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/wmma/wmma_padding.cu)
- Use in training: Bank-conflict-free layout when warps read smem-resident state/weight tiles column-wise
- Pitfalls: Padding wastes smem and breaks alignment, permutation keeps smem size - the mma PTX track uses permutation
- Pitfalls: Loads (cp.async) and reads (ldmatrix) must use the same permutation formula

```
uint32_t A_smem_lane_addr = __cvta_generic_to_shared(&smem[A_smem_idx][0]) +
    ((lane_id % CHUNK_COPY_LINE_LANES +
      (A_smem_idx % (CHUNK_COPY_LINE_LANES * SMEM_BANK_ROWS)) / SMEM_BANK_ROWS) %
     CHUNK_COPY_LINE_LANES) * THREAD_COPY_BYTES;
```

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- Evidence: [include/types/shared/st.cuh · st::swizzle_bytes](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/include/types/shared/st.cuh)
- Use in training: Design that bakes swizzling into the type so users need not care
- Pitfalls: tile rows/cols must be multiples of the base tile size (static_assert)

```
static_assert(_swizzle_bytes == 0 || _swizzle_bytes == 32 || _swizzle_bytes == 64 || _swizzle_bytes == 128);
```

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/marlin_cuda_kernel.cu · transform_a](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- Use in training: Basic trick for every hand kernel staging tiles in shared memory (attention, GEMM, stencils)

```
auto transform_a = [&] (int i) {
  int row = i / a_gl_rd_delta_o;
  return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ row;
};
int a_sh_wr_trans[a_sh_wr_iters]; // loops fully unrolled and static, so precompute
```

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cute/swizzle.hpp · Swizzle::apply](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cute/swizzle.hpp), [examples/cute/tutorial/sgemm_sm80.cu · swizzle_atom = composition(Swizzle<3,3,3>{}, ...)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu)
- Use in training: Use an XOR swizzle instead of padding for 2D shared-memory tiles to remove conflicts without wasting capacity
- Pitfalls: TMA/wgmma require the hardware swizzle mode (32/64/128B) to match the smem layout

```
return offset ^ shiftr(offset & yyy_msk{}, msk_sft{});   // ZZZ ^= YYY
```

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- Evidence: [include/flashinfer/permuted_smem.cuh · smem_t::get_permuted_offset](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/permuted_smem.cuh)
- Use in training: Shortest swizzle formula for conflict-free cp.async 128-bit loads + ldmatrix

```
if constexpr (swizzle_mode == SwizzleMode::k128B) return i * stride + (j ^ (i % 8));
else return i * stride + (j ^ ((i / 2) % 4));   // 64B
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [02_matmul_sm80/common.h · swizzle_better](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/common.h), [02_matmul_sm80/README.md · v3 (pad shared memory) / v4 (swizzle shared memory)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md)
- Effect: claim: A100 padding 53.46% → swizzle 61.20% SOL, 5090 76.60% → 84.69%; source: 02_matmul_sm80/README.md; conditions: BF16 4096^3
- Use in training: Apply to every smem tile read via ldmatrix (policy weights, observation batches)
- Pitfalls: Precompute swizzled addresses outside the loop (v5/v6) — address math itself can become the bottleneck
- Pitfalls: v5 regressed on A100 (51.42%) — re-measure per GPU

```
template <int STRIDE> uint32_t swizzle_better(uint32_t row, uint32_t col) {
  if constexpr (STRIDE >= 128)
    col ^= (row % 8) / std::max(128 / STRIDE, 1);
  return row * STRIDE + col * 16;
}
```

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- Evidence: [mlir/lib/Dialect/NVGPU/Transforms/OptimizeSharedMemory.cpp · permuteVectorOffset](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/OptimizeSharedMemory.cpp)
- Use in training: Use directly as the formula to remove conflicts without padding in 2D shared-memory tiles of hand-written CUDA/Triton kernels
- Pitfalls: All read/write indices of the same shared-memory buffer must be transformed together (getShmReadAndWriteOps) — missing one gives wrong values
- Pitfalls: Not applicable if the column size is not a power of two

```
constexpr int64_t kSharedMemoryLineSizeBytes = 128;
constexpr int64_t kDefaultVectorSizeBits = 128;
/// `result = xor(floordiv(srcIdxVal,permuteEveryN),
///               floordiv(tgtIdxVal,vectorSize))) + tgtIdxVal % vectorSize`
const int64_t permuteEveryN = std::max<int64_t>(1, kSharedMemoryLineSizeBytes /
    ((memrefTy.getDimSize(tgtDim) * memrefTy.getElementTypeBitWidth()) / 8));
Value permutedVectorIdx = arith::XOrIOp::create(b, loc, indices[tgtDim], srcBits);
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- Evidence: [src/kernels/8_kernel_bank_extra_col.cuh · extraCols](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/8_kernel_bank_extra_col.cuh), [src/kernels/7_kernel_resolve_bank_conflicts.cuh · Bs linearize](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/7_kernel_resolve_bank_conflicts.cuh), [scripts/bank_calc.py · bank calculation script](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/scripts/bank_calc.py)
- Effect: claim: Kernel 7 16213.4, kernel 8 16459.2 GFLOP/s (kernel 5 15971.7); source: README.md; conditions: A6000
- Use in training: When placing 2D tiles in shared memory, look at ncu's bank-conflict metric and add padding/XOR swizzle
- Pitfalls: Padding increases shared-memory use and can reduce the block count
- Pitfalls: If the vector store and padding width do not match, alignment breaks

```
const int extraCols = 5;
__shared__ float Bs[BK * (BN + extraCols)];   // row-end padding spreads accesses over different banks
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/quantization/marlin/marlin_template.h · Marlin (transform_a)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h)
- Use in training: In hand-written GEMM and attention kernels, lay out shared-memory tiles read via ldmatrix with an XOR swizzle
- Pitfalls: The loop must be fully unrolled for the transformed addresses to be precomputed into a register array

```
auto transform_a = [&](int i) {
  int row = i / a_gl_rd_delta_o;
  return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ (row % 8);
};
// ... all shared memory accesses are static, we simply precompute
// both transformed reads and writes.
```

