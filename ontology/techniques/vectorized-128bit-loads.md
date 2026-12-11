# 정렬 안 맞는 앞부분만 스칼라로 처리하고 나머지는 128비트 벡터 적재 (`vectorized-128bit-loads`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 8개

다른 이름: Coalesce 패스가 축 정보(contiguity·divisibility)로 스레드당 128비트 벡터화 자동 선택 / SGEMV 행을 float4로 재해석해 4원소씩 적재 / TV 레이아웃으로 스레드당 128비트(FP32 4 / BF16 8) 연속 + cp.async GMEM→SMEM 후 레지스터 / dtype 무관 128비트(int4) 패킹 구조체로 LDG.128/STS.128 강제 / float4(128비트) 벡터 로드·스토어와 A 타일 전치 저장 / int4/float4 128비트 적재·저장 + A 타일 smem 전치로 LDS.128 가능하게 / 마지막 축 바이트가 16의 배수·주소 16B 정렬·stride 정렬일 때만 float4 로 전역↔타일 복사(런타임 검사, aligned=True면 컴파일 검사) / 정렬 안 맞는 앞부분만 스칼라로 처리하고 나머지는 128비트 벡터 적재

## 사례

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- 근거: [media/2025-07-10-membound-sol.md · copy_atom_load_X_async (num_bits_per_copy=128)](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- 학습에 쓰는 법: 메모리형 커널은 128비트 coalesced 로드가 첫 조건

```
copy_atom_load_X_async = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), gX.element_type, num_bits_per_copy=128)
```

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- 근거: [matvec/kernels/vectorized_4.cu · reinterpret_cast<float4*>(matd + bid * N)](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/matvec/kernels/vectorized_4.cu)
- 학습에 쓰는 법: 배치 1 정책 추론(GEMV)을 대역폭 한계까지
- 함정: N이 4의 배수가 아니면 꼬리 처리 필요

```
float4* mat_row = reinterpret_cast<float4*>(matd + bid * N);
float4* vec = reinterpret_cast<float4*>(vecd);
for (int col = tid; col < n_float4s; col += blockDim.x) { float4 matval = mat_row[col]; ... }
```

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/native/tile.h · tile_vectorized_check_t::tile_can_vectorize](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile.h)
- 학습에 쓰는 법: 관측·상태 배열의 마지막 축을 16바이트 배수로 패딩해 벡터 로드 경로를 타게
- 함정: vec3 last_dim=3 은 36B 라 마지막 float4 가 넘쳐 읽음 → 거부(주석 예)
- 함정: 비정렬 128비트 로드는 정의되지 않은 동작

```
static constexpr bool size_aligned = last_dim_bytes % (int)sizeof(float4) == 0;
ok = ok && (reinterpret_cast<uint64_t>(global128) % sizeof(float4) == 0);
ok = ok && (global.data.strides[d] % sizeof(float4) == 0);
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/cuda_utils.cuh · Packed128 / load128 / store128 (x128, f128)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh)
- 학습에 쓰는 법: 원소별 커널(옵티마이저·활성·노름·관측 정규화)을 BF16이면 8개씩 한 명령으로 읽고 쓰게 해 대역폭 상한에 붙인다.
- 함정: 주소가 16바이트 정렬이어야 한다(matmul_cublaslt도 정렬 검사 후 실패 처리).
- 함정: 끝자리(V가 x128::size 배수 아님)는 별도 경계 루프로 처리해야 본 루프에서 경계 검사를 뺄 수 있다.

```
template<class ElementType>
struct alignas(16) Packed128 { ...
    static constexpr const size_t size = sizeof(int4) / sizeof(ElementType);
    ElementType payload[size]; };
__device__ Packed128<E> load128(const E* a) {
    return Packed128<E>{*reinterpret_cast<const int4*>(a)}; }
```

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- 근거: [src/05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu · load_data_to_shared_memory_transposed_vectorized](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/05_2d_block_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu), [https://siboehm.com/articles/22/CUDA-MMM · Kernel 6: Vectorize SMEM and GMEM Accesses](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/https://siboehm.com/articles/22/CUDA-MMM)
- 효과: claim: V05 11.1 → V05 vectorized 19.7 TFLOPS; source: README.md; conditions: RTX 3090 FP32
- 학습에 쓰는 법: 관측·상태 벡터 입출력을 16바이트 단위로 묶어 명령 수를 1/4로
- 함정: V02·V03에서는 벡터화가 오히려 느려짐(2.66→1.91, 8.91→4.05) — 스레드 타일이 작으면 역효과
- 함정: 정렬을 컴파일러가 증명 못 하므로 reinterpret_cast 필요

```
*reinterpret_cast<int4*>(&register_values[r][v * NUM_VECTOR_UNITS]) =
    *reinterpret_cast<int4 const*>(&thread_block_tile[row + v * NUM_VECTOR_UNITS]);
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- 근거: [src/kernels/6_kernel_vectorize.cuh · sgemmVectorize](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/6_kernel_vectorize.cuh), [src/kernels/10_kernel_warptiling.cuh · wt::loadFromGmem](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh)
- 효과: claim: 6번 벡터화 18237.3 GFLOP/s (5번 15971.7); source: README.md; conditions: A6000
- 학습에 쓰는 법: 관측·상태 버퍼를 16바이트 정렬로 잡고 float4 로 읽어 LDG 명령 수를 1/4 로
- 함정: 포인터가 16바이트 정렬이 아니면 미정의 동작 — 행 길이(K, N)가 4의 배수라는 가정

```
const float4 tmp = reinterpret_cast<const float4 *>(&A[(innerRowA + offset) * K + innerColA * 4])[0];
As[(innerColA * 4 + 0) * BM + innerRowA + offset] = tmp.x;   // 전치해서 공유메모리에 → 읽을 때 연속
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [lib/Dialect/TritonGPU/Transforms/Coalesce.cpp · maxVectorSize = 128 / bitwidth](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp), [python/tutorials/03-matrix-multiplication.py · tl.multiple_of / tl.max_contiguous](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/03-matrix-multiplication.py)
- 학습에 쓰는 법: 텐서 크기를 16 배수로 패딩해 Triton 이 벡터 로드를 고르게 한다
- 함정: 포인터 정렬·stride 가 16 배수임을 컴파일러가 모르면 스칼라 로드로 떨어짐 — tl.multiple_of 힌트나 정수 인자 16배수 특수화에 의존

```
int maxVectorSize = 128 / getIntOrFloatOrPtrBitWidth(type.getElementType());
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/layernorm_kernels.cu · rms_norm_kernel (vectorize_read_with_alignment)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/layernorm_kernels.cu), [csrc/cuda_vec_utils.cuh · vec_n_t](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/cuda_vec_utils.cuh)
- 학습에 쓰는 법: 정규화·활성 같은 원소별 커널은 벡터 적재와 fp32 누적, CUB 블록 축약으로 쓴다
- 함정: 누적은 fp32 로(입력이 bf16 이어도) — 아니면 분산 계산이 무너진다

```
vllm::vectorize_read_with_alignment<VEC_SIZE>(
    input_row, hidden_size, threadIdx.x, blockDim.x, vec_op, scalar_op);
using BlockReduce = cub::BlockReduce<float, 1024>;
variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);
```

