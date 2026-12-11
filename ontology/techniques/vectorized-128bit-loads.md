# 정렬 안 맞는 앞부분만 스칼라로 처리하고 나머지는 128비트 벡터 적재 (`vectorized-128bit-loads`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 4개 · 씨앗 목록에 없는 새 기법

다른 이름: Coalesce 패스가 축 정보(contiguity·divisibility)로 스레드당 128비트 벡터화 자동 선택 / dtype 무관 128비트(int4) 패킹 구조체로 LDG.128/STS.128 강제 / float4(128비트) 벡터 로드·스토어와 A 타일 전치 저장 / 정렬 안 맞는 앞부분만 스칼라로 처리하고 나머지는 128비트 벡터 적재

## 사례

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

