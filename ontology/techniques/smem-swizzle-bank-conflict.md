# 행 번호 하위 3비트로 16B 열 인덱스 XOR(swizzle_better) — 패딩보다 빠름 (`smem-swizzle-bank-conflict`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `latency-bound`, `memory-bandwidth`
- 사용 저장소: 9개

다른 이름: 128비트 단위 permuted smem — offset = i*stride + (j ^ (i % 8)) (128B 모드) / CuTe Swizzle<B,M,S> — 주소 비트 XOR 로 뱅크 충돌 없는 공유메모리 레이아웃 / XOR 기반 공유메모리 주소 스위즐로 ldmatrix 읽기·쓰기 뱅크 충돌 제거, 변환 주소는 미리 계산 / smem 행마다 16B 청크 위치를 순열(XOR식)로 바꿔 ldmatrix 뱅크 충돌 제거(WMMA는 패딩) / 공유 타일 st 가 열 바이트 크기에 맞춰 32/64/128B 스위즐 자동 선택 / 공유메모리 인덱스 하위 비트를 행 인덱스 비트로 XOR(128B 라인·128bit 벡터 기준)해 뱅크 충돌 제거, 행이 128B 보다 짧으면 N행마다 바꿈 / 공유메모리 인덱스를 행 번호 XOR 로 섞어 16B 블록 읽기·쓰기 모두 뱅크 충돌 0 / 공유메모리 패딩·선형화(스위즐)로 뱅크 충돌 제거 / 행 번호 하위 3비트로 16B 열 인덱스 XOR(swizzle_better) — 패딩보다 빠름

## 사례

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- 근거: [src/mma/mma_async_stage3.cu · A_smem_lane_addr (CHUNK_COPY_LINE_LANES, SMEM_BANK_ROWS 순열)](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu), [src/wmma/wmma_padding.cu · padding 변형](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/wmma/wmma_padding.cu)
- 학습에 쓰는 법: smem에 올린 상태·가중치 타일을 워프가 열 방향으로 읽을 때 뱅크 충돌 없는 배치
- 함정: 패딩은 smem 낭비·정렬 깨짐, 순열은 smem 그대로 — mma PTX 쪽은 순열 채택
- 함정: 적재(cp.async)와 읽기(ldmatrix)가 같은 순열식을 써야 함

```
uint32_t A_smem_lane_addr = __cvta_generic_to_shared(&smem[A_smem_idx][0]) +
    ((lane_id % CHUNK_COPY_LINE_LANES +
      (A_smem_idx % (CHUNK_COPY_LINE_LANES * SMEM_BANK_ROWS)) / SMEM_BANK_ROWS) %
     CHUNK_COPY_LINE_LANES) * THREAD_COPY_BYTES;
```

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- 근거: [include/types/shared/st.cuh · st::swizzle_bytes](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/include/types/shared/st.cuh)
- 학습에 쓰는 법: 사용자가 스위즐을 신경 쓰지 않게 타입에 박는 설계
- 함정: 타일 행·열이 기본 타일 크기의 배수여야 함(static_assert)

```
static_assert(_swizzle_bytes == 0 || _swizzle_bytes == 32 || _swizzle_bytes == 64 || _swizzle_bytes == 128);
```

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/marlin_cuda_kernel.cu · transform_a](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- 학습에 쓰는 법: 공유메모리에 타일을 올리는 모든 손 커널(어텐션·GEMM·스텐실)의 기본 요령

```
auto transform_a = [&] (int i) {
  int row = i / a_gl_rd_delta_o;
  return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ row;
};
int a_sh_wr_trans[a_sh_wr_iters]; // 루프가 다 풀려 정적이므로 미리 계산
```

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cute/swizzle.hpp · Swizzle::apply](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cute/swizzle.hpp), [examples/cute/tutorial/sgemm_sm80.cu · swizzle_atom = composition(Swizzle<3,3,3>{}, ...)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu)
- 학습에 쓰는 법: 공유메모리 2D 타일은 패딩 대신 XOR 스위즐로 용량 낭비 없이 충돌 제거
- 함정: TMA/wgmma 는 하드웨어 스위즐 모드(32/64/128B)와 smem 레이아웃이 일치해야 함

```
return offset ^ shiftr(offset & yyy_msk{}, msk_sft{});   // ZZZ ^= YYY
```

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- 근거: [include/flashinfer/permuted_smem.cuh · smem_t::get_permuted_offset](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/permuted_smem.cuh)
- 학습에 쓰는 법: cp.async 128비트 적재 + ldmatrix 를 충돌 없이 쓰는 가장 짧은 스위즐 공식

```
if constexpr (swizzle_mode == SwizzleMode::k128B) return i * stride + (j ^ (i % 8));
else return i * stride + (j ^ ((i / 2) % 4));   // 64B
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [02_matmul_sm80/common.h · swizzle_better](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/common.h), [02_matmul_sm80/README.md · v3 (pad shared memory) / v4 (swizzle shared memory)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md)
- 효과: claim: A100 패딩 53.46% → 스위즐 61.20% SOL, 5090 76.60% → 84.69%; source: 02_matmul_sm80/README.md; conditions: BF16 4096^3
- 학습에 쓰는 법: ldmatrix로 읽는 모든 smem 타일(정책 가중치, 관측 배치)에 적용
- 함정: 스위즐 주소를 루프 밖에서 미리 계산(v5·v6) — 주소 계산 자체가 병목이 되기도
- 함정: v5는 A100에서 회귀(51.42%) — GPU마다 재측정

```
template <int STRIDE> uint32_t swizzle_better(uint32_t row, uint32_t col) {
  if constexpr (STRIDE >= 128)
    col ^= (row % 8) / std::max(128 / STRIDE, 1);
  return row * STRIDE + col * 16;
}
```

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- 근거: [mlir/lib/Dialect/NVGPU/Transforms/OptimizeSharedMemory.cpp · permuteVectorOffset](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/OptimizeSharedMemory.cpp)
- 학습에 쓰는 법: 직접 짠 CUDA/Triton 커널의 2D 공유메모리 타일에 패딩 없이 충돌을 없애는 공식으로 그대로 쓴다
- 함정: 같은 공유메모리 버퍼의 모든 읽기·쓰기 인덱스를 함께 변환해야 함(getShmReadAndWriteOps) — 하나라도 빠지면 틀린 값
- 함정: 열 크기가 2의 거듭제곱이 아니면 적용 불가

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

- 근거: [src/kernels/8_kernel_bank_extra_col.cuh · extraCols](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/8_kernel_bank_extra_col.cuh), [src/kernels/7_kernel_resolve_bank_conflicts.cuh · Bs linearize](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/7_kernel_resolve_bank_conflicts.cuh), [scripts/bank_calc.py · bank 계산 스크립트](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/scripts/bank_calc.py)
- 효과: claim: 7번 16213.4, 8번 16459.2 GFLOP/s (5번 15971.7); source: README.md; conditions: A6000
- 학습에 쓰는 법: 공유메모리에 2D 타일을 둘 때 ncu 의 bank conflict 지표를 보고 패딩/XOR 스위즐을 넣는다
- 함정: 패딩은 공유메모리 사용량을 늘려 블록 수를 줄일 수 있음
- 함정: 벡터 스토어와 패딩 폭이 안 맞으면 정렬이 깨짐

```
const int extraCols = 5;
__shared__ float Bs[BK * (BN + extraCols)];   // 행 끝 패딩으로 같은 뱅크 접근 분산
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/quantization/marlin/marlin_template.h · Marlin (transform_a)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h)
- 학습에 쓰는 법: 직접 쓰는 GEMM·어텐션 커널에서 ldmatrix 로 읽을 공유메모리 타일은 XOR 스위즐로 배치한다
- 함정: 루프가 완전히 언롤되어야 변환된 주소를 레지스터 배열로 미리 계산할 수 있다

```
auto transform_a = [&](int i) {
  int row = i / a_gl_rd_delta_o;
  return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ (row % 8);
};
// ... all shared memory accesses are static, we simply precompute
// both transformed reads and writes.
```

