# 공유메모리 패딩·선형화(스위즐)로 뱅크 충돌 제거 (`smem-swizzle-bank-conflict`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 4개 · 씨앗 목록에 없는 새 기법

다른 이름: CuTe Swizzle<B,M,S> — 주소 비트 XOR 로 뱅크 충돌 없는 공유메모리 레이아웃 / XOR 기반 공유메모리 주소 스위즐로 ldmatrix 읽기·쓰기 뱅크 충돌 제거, 변환 주소는 미리 계산 / 공유메모리 인덱스를 행 번호 XOR 로 섞어 16B 블록 읽기·쓰기 모두 뱅크 충돌 0 / 공유메모리 패딩·선형화(스위즐)로 뱅크 충돌 제거

## 사례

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

