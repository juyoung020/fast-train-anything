# 프로그램 id를 GROUP_SIZE_M 묶음 순서로 재배치(tl.swizzle2d)해 같은 A 행 타일을 연속 블록이 공유, L2 적중률 향상 (`l2-tile-rasterization-swizzle`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 12개

다른 이름: CTA 순서를 2D 묶음(스위즐)으로 래스터해 L2 재사용 증가 / GEMM 프로그램 id를 GROUP_M 행 묶음 순서로 재배열해 L2 재사용 증가 / GROUP_SIZE_M 묶음 프로그램 순서(그룹 래스터)로 L2 적중률 향상 / PID→타일 매핑의 L2 그룹(l2_groupings)·persistent_blocked 를 탐색 축으로 둠 / T.use_swizzle(panel_size=10) 로 블록 순서를 패널 단위로 바꿔 L2 재사용 / blockIdx 를 log_tile 비트로 섞어 인접 CTA 가 같은 A 행 타일을 공유하게 래스터 / planar_snake 로 출력 타일 순서를 뱀 모양(grid_tile_width 폭)으로 순회해 L2 재사용 / 그리드 z축으로 열 띠를 나누고 짝수/홀수 띠 행 방향을 뒤집는 블록 스위즐(L2 적중) / 스레드블록 순서 스위즐(swizzle_log)로 인접 블록이 같은 A/B 타일을 공유해 캐시 재사용 / 타일 처리 순서를 Hilbert 곡선·그룹 래스터로 바꿔 L2 재사용 높이기 / 프로그램 ID를 GROUP_SIZE_M 묶음으로 swizzle 해 L2 재사용 / 프로그램 id를 GROUP_SIZE_M 묶음 순서로 재배치(tl.swizzle2d)해 같은 A 행 타일을 연속 블록이 공유, L2 적중률 향상

## 사례

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- 근거: [src/mma/mma_async_stage3.cu · block_tile_i = (blockIdx.z % 2) ? ((gridDim.y - blockIdx.y - 1) * ...) ; dim3 grid(BLOCK_STRIDE, ...)](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu)
- 학습에 쓰는 법: 큰 GEMM 블록 발사 순서를 띠 단위로 묶어 동시 실행 블록이 같은 A행을 공유
- 함정: BLOCK_STRIDE=16 고정 — GPU·크기별 튜닝 필요

```
const size_t block_tile_i =
    (blockIdx.z % 2) ? ((gridDim.y - blockIdx.y - 1) * BLOCK_COL_TILES) : (blockIdx.y * BLOCK_COL_TILES);
dim3 grid(BLOCK_STRIDE, div_ceil(M, BLOCK_ROWS), div_ceil(N, BLOCK_COLS * BLOCK_STRIDE));
```

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/kernels/polar_express.py · _pid_to_block (tl.swizzle2d, GROUP_SIZE_M=8)](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py)
- 학습에 쓰는 법: 직접 쓰는 Triton GEMM은 항상 그룹 순서 타일 매핑부터.

```
pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
```

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/threadblock/threadblock_swizzle.h · GemmIdentityThreadblockSwizzle](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/threadblock/threadblock_swizzle.h), [media/docs/cpp/efficient_gemm.md · Threadblock Rasterization](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- 학습에 쓰는 법: 대형 GEMM·어텐션에서 연속 실행되는 블록이 같은 입력 타일을 공유하도록 블록 번호→타일 매핑을 바꾼다
- 함정: 스위즐 폭은 문제 형상에 따라 튜닝 대상(log_swizzle_size)

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · plgpu.planar_snake](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py)
- 학습에 쓰는 법: 지속형 GEMM 커널의 타일 순회 순서

```
m_cluster_idx, n_cluster_idx = plgpu.planar_snake(
    lin_idx, (m_iters, n_iters), config.grid_minor_dim, config.grid_tile_width)
```

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/newton_schulz_triton.py · _pid_to_block](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- 학습에 쓰는 법: Triton GEMM 계열 커널에서 같은 A 행 타일을 쓰는 블록들을 연달아 실행시켜 L2 적중률을 높인다.

```
pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
```

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- 근거: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · get_block_idx_mapping / get_log_tile](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- 학습에 쓰는 법: 큰 GEMM 손 커널에서 L2 재사용을 높이는 블록 순서

```
return make_uint2((blockIdx_x >> log_tile),
                  (blockIdx_y << log_tile) + ((blockIdx_x) & ((1 << (log_tile)) - 1)));
```

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- 근거: [mlx/backend/metal/matmul.cpp · steel_matmul_regular (swizzle_log)](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp)
- 학습에 쓰는 법: 큰 GEMM 그리드 순서를 L2 재사용 순으로 바꾼다
- 함정: 행 타일 수가 적으면(tm<=3) 스위즐 이득 없음

```
// TODO: Explore device-based tuning for swizzle
int swizzle_log = tm <= 3 ? 0 : 1;
if (devc == 's' || devc == 'c') swizzle_log = 2;
else if (devc == 'd') swizzle_log = (M > N) ? 0 : 2;
int tile = 1 << swizzle_log;
tn = tn * tile;
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/matmul/matmul_12.cuh · rot / createHilbert](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh), [gb300/nvfp4/README.md · Schedulers: raster pocket-8x4 hilbert owned-* auto](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/README.md)
- 학습에 쓰는 법: 큰 GEMM·스텐실에서 동시에 도는 블록들이 같은 A행·B열을 공유하도록 순서를 짠다
- 함정: siboehm 블로그는 L2 적중률이 이미 ~80%면 효과 없다고 보고 — 측정 후 채택

### [pytorch/helion](../../analyses/pytorch__helion.md)

- 근거: [README.md · l2_groupings / pid_type](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/README.md)
- 학습에 쓰는 법: matmul 류 커널에서 L2 재사용을 위한 타일 순서 그룹화

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/kernel/templates/triton_mm.py.jinja · re-order program ID for better L2 performance](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/kernel/templates/triton_mm.py.jinja)
- 학습에 쓰는 법: 큰 배치 정책·가치망 GEMM을 직접 Triton으로 짤 때 기본으로 넣는다
- 함정: tl.max_contiguous/tl.multiple_of 힌트는 스트라이드가 연속일 때만 붙임(틀리면 잘못된 벡터 로드)

```
width = GROUP_M * grid_n
group_id = pid // width
group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
pid_m = group_id * GROUP_M + (pid % group_size)
pid_n = (pid % width) // (group_size)
```

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- 근거: [examples/gemm/example_gemm_advanced_autotune.py · T.use_swizzle](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm_advanced_autotune.py)
- 학습에 쓰는 법: 큰 GEMM 에서 L2 적중률 향상

```
T.use_swizzle(panel_size=10, enable=enable_rasteration)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/03-matrix-multiplication.py · matmul_kernel (group_id, first_pid_m)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/03-matrix-multiplication.py)
- 학습에 쓰는 법: Triton 으로 쓴 학습 GEMM·융합 커널에 그룹 래스터를 넣어 L2 재사용
- 함정: 마지막 그룹은 작을 수 있음(min 처리 필수)

```
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

