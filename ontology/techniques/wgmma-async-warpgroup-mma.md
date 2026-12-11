# wgmma.mma_async(m64nNk16) + 공유메모리 디스크립터(128B 스위즐) 비동기 텐서코어 (`wgmma-async-warpgroup-mma`)

- 분류: `tensor-cores`
- 병목: `latency-bound`, `register-pressure`, `tensor-core-underuse`
- 사용 저장소: 3개

다른 이름: Hopper wgmma — 128스레드 워프그룹이 smem 기술자로 비동기 MMA, commit/wait 로 겹치기 / delay_release=1 + wgmma_wait(1) 로 WGMMA 하나를 항상 비행 중으로 유지해 텐서코어 파이프라인을 비우지 않음 / wgmma.mma_async(m64nNk16) + 공유메모리 디스크립터(128B 스위즐) 비동기 텐서코어

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · mma (warpgroup_arrive / warpgroup_commit_batch / warpgroup_wait)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [examples/cute/tutorial/hopper/wgmma_tma_sm90.cu · wgmma 예제](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)
- 학습에 쓰는 법: H100 학습 커널은 wgmma 를 써야 텐서코어 정격에 근접, mma.sync 는 절반 수준(추정:)
- 함정: SS(둘 다 smem)/RS(A 레지스터) 변형 선택 — RS 는 A 변환(혼합 정밀) 시 유리

```
warpgroup_arrive();
cute::gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), accum);
warpgroup_commit_batch();
warpgroup_wait<K_PIPE_MMAS>();
```

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · matmul_kernel.mma_body](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py), [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md · delay_release](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md)
- 학습에 쓰는 법: 직접 Hopper GEMM 작성 시 MMA 1개 비행 유지 + 버퍼 해제 1단계 지연
- 함정: delay_release 없이 wgmma 를 기다리지 않으면 파이프라인이 아직 읽는 버퍼를 덮어씀 — 조용한 데이터 경쟁

```
def mma_body(idxs, a_smem, b_smem, acc_ref):
  plgpu.wgmma(acc_ref, a_smem.at[wg_m_slice], b_smem.at[:, wg_n_slice])
  plgpu.wgmma_wait(delay_release)
  return acc_ref
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/matmul/matmul_12.cuh · make_smem_desc / wgmma256 / warpgroup_arrive / warpgroup_commit_batch](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- 학습에 쓰는 법: Hopper에서 BF16 정책·가치망 학습 GEMM의 상한을 cuBLAS 수준으로 끌어올리는 기본 단위
- 함정: 첫 k 반복만 ScaleD=0(누산기 초기화), 이후 1 — 템플릿 인자로 분기 제거
- 함정: TMA 텐서맵 스위즐(CU_TENSOR_MAP_SWIZZLE_128B)과 디스크립터 스위즐 비트가 일치해야 함

```
desc |= matrix_descriptor_encode((uint64_t)16) << 16;
desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
desc |= 1llu << 62; // 128B swizzle
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 ..."
```

