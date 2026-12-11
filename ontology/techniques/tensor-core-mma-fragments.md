# ldmatrix.x4로 smem→레지스터 fragment, mma.sync.m16n8k16 직접 발행 (`tensor-core-mma-fragments`)

- 분류: `tensor-cores`
- 병목: `instruction-throughput`, `tensor-core-underuse`
- 사용 저장소: 5개

다른 이름: WMMA fragment로 워프 타일을 텐서코어에 올리기 / WMMA → WGMMA → tcgen05 단계별 텐서코어 도입 효과(교육 커널) / ldmatrix(LDSM) 로 공유메모리→레지스터 조각 적재 후 mma.sync(16x8x16) / ldmatrix.x4(8x8 b16 타일 4개) → mma.m16n8k16, cvta로 32비트 smem 주소 / ldmatrix.x4로 smem→레지스터 fragment, mma.sync.m16n8k16 직접 발행

## 사례

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- 근거: [src/common/ptx.h · LDMATRIX_X4 / HMMA16816](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/common/ptx.h)
- 학습에 쓰는 법: WMMA보다 fragment 배치를 직접 통제해 레지스터 재사용·이중 버퍼를 가능하게
- 함정: f16 누산은 큰 K에서 정밀도 손실 — 학습에는 f32 누산(.f32.f16.f16.f32) 사용

```
asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" ...);
asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n" ...);
```

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- 근거: [kernels/gemm/educational_b200/README.md · Level 04~06](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/README.md)
- 효과: claim: CUDA 코어 11 → WMMA 26 → TMA+WMMA 55 → tcgen05+TMA 293 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: B200 4096^3
- 학습에 쓰는 법: 텐서코어 세대에 맞는 MMA 명령을 쓰는 것이 단일 최대 이득
- 함정: BF16 단순 루프는 CUDA 코어에서 FP32 변환이 끼어 FP32 루프보다 느림(Level 01 vs 02 주석)

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [examples/cute/tutorial/sgemm_sm80.cu · SM75_U32x4_LDSM_N / SM80_16x8x16_F16F16F16F16_TN](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu)
- 학습에 쓰는 법: Ampere/Ada(RTX 30·40) 에선 wgmma 가 없으므로 cp.async + ldmatrix + mma.sync 가 텐서코어 최상 경로
- 함정: ldmatrix 의 스레드-원소 매핑과 mma 조각 레이아웃을 맞춰야 함(CuTe 가 자동 계산)

```
TiledCopy copyA = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, half_t>{}, ...);
TiledMMA mmaC = make_tiled_mma(SM80_16x8x16_F16F16F16F16_TN{}, ...);
Copy_Atom<SM75_U32x4_LDSM_N, half_t> s2r_atom_A;
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [02_matmul_sm80/README.md · Lessons learned: ldmatrix / mma / cvta](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md)
- 학습에 쓰는 법: Ampere 이상에서 직접 텐서코어 커널 작성의 최소 단위
- 함정: PTX는 smem 주소를 32비트로 기대 — generic 포인터를 cvta로 변환
- 함정: 일반 행 배치에서 ldmatrix는 뱅크 충돌

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- 근거: [src/07_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_wmma_vectorized_memory_access.cu · nvcuda::wmma::mma_sync](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/07_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_wmma_vectorized_memory_access.cu)
- 효과: claim: FP16 V06 vec 28.5 → V07 vec 55.0 TFLOPS; source: README.md; conditions: RTX 3090
- 학습에 쓰는 법: FP16/BF16 정책망 학습에서 SIMT 커널을 WMMA로 바꾸는 최소 단계
- 함정: cuBLAS 139 TFLOPS의 40% — 텐서코어는 smem 공급(cp.async, 스위즐, 다단 파이프라인) 없이 굶는다

