# 타일링(smem 재사용)·privatization(지역 변수 복사) 점검 예제 (`shared-memory-stencil-cache`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 6개

다른 이름: Pooling·1D Conv·Matmul 퍼즐에서 블록 입력을 smem에 한 번 올리고 재사용 / memopt — 한 차원(loopdim)을 스레드 내부 루프로 돌리며 읽기 전용 스텐실 입력을 공유메모리·레지스터에 순환 캐시 / 블록 로컬 스토리지(BLS) — 구조 for 루프의 이웃 읽기를 블록 공유메모리 스크래치패드로 자동 전환 / 블록 행(threadIdx.y==0)이 평가점·법선을 공유메모리에 적재, 정점은 전역(L1) 유지 / 커널 시작에 반복 데이터 디스크립터(IterativeSolveData)를 공유메모리로 복사 / 타일링(smem 재사용)·privatization(지역 변수 복사) 점검 예제

## 사례

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- 근거: [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · solveBlockPartition (__shared__ IterativeSolveData iterativeData)](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- 학습에 쓰는 법: 모든 스레드가 읽는 포인터 묶음은 공유메모리에 한 번 올려 전역 로드 반복 제거

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- 근거: [lecture_008/tiling.cu · 타일 matmul](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/tiling.cu), [lecture_008/privatization.cu · vectorAddPrivatized](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/privatization.cu)
- 학습에 쓰는 법: 같은 전역 주소를 여러 번 갱신하는 집계(히스토그램·리플레이 우선순위)는 블록 사적 사본 후 병합
- 함정: privatization 예제는 재사용이 없어 효과 없음 — 히스토그램처럼 같은 주소를 여러 번 갱신할 때 의미(privatization2.cu)

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- 근거: [src/memopt.jl · memopt (optvars, loopdim, loopsize, optranges, use_shmemhalos, MAX_AUTO_OPTVARS)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/memopt.jl), [src/memopt.jl · loop (loopoffset = (blockIdx().z-1)*loopsize)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/memopt.jl)
- 학습에 쓰는 법: 격자 환경의 스텐실 갱신에서 z축 루프를 스레드 안에 두고 이웃 값을 레지스터에 굴려 전역 메모리 재읽기 제거.
- 함정: 2-index 커널은 shared-memory 관련 키워드 미지원(오류).
- 함정: 단일 점만 읽는 배열은 캐시 대상에서 자동 제외(remove_single_point_optvars).

```
if optvars == (Symbol(""),)
    optvars = Tuple(A for A in keys(readonlyvars) if ...)
    if length(optvars) > MAX_AUTO_OPTVARS
        # 접근 횟수 많은 읽기 전용 배열부터 자동 선택
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · kernel_influence (sharedCollocX/Y/Z, sharedNormalX/Y/Z)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- 효과: claim: 정점까지 공유메모리에 넣으면 L1 적중률이 나빠졌다(주석); source: vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh; conditions: 저자 프로파일, 수치 미기재
- 학습에 쓰는 법: 쌍 상호작용 커널은 재사용 많은 축만 공유메모리에, 나머지는 L1 에 맡기고 프로파일로 판정.
- 함정: 모든 입력을 공유메모리에 넣는 것이 항상 이득은 아님 — 재사용 많은 쪽만
- 함정: if (j >= n || i >= m) return 이 sync 보다 앞에 있어 경계 블록에서 일부 스레드가 sync 에 도달하지 않음(추정: 미정의 동작 위험)

```
if (threadIdx.y == 0) {
    sharedCollocX[threadIdx.x] = collocs[0*collocs_ld + i]; ...
}
cg::this_thread_block().sync();
// Tried to put them in shared memory but got worse L1 hit rate.
const float3 vertex0{v[0*v_ld + v0], v[1*v_ld + v0], v[2*v_ld + v0]};
```

### [srush/GPU-Puzzles](../../analyses/srush__GPU-Puzzles.md)

- 근거: [GPU_puzzlers.py · Puzzle 9 Pooling / 11 1D Convolution / 14 Matrix Multiply](https://github.com/srush/GPU-Puzzles/blob/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb/GPU_puzzlers.py)
- 학습에 쓰는 법: 스텐실형 시뮬(격자 유체·필드)의 smem 재사용 연습

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/transforms/make_block_local.cpp · make_block_local_offload](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_block_local.cpp)
- 학습에 쓰는 법: 격자 기반 시뮬(MPM P2G/G2P, 스텐실)에서 ti.block_local 힌트로 공유메모리 캐시
- 함정: 쓰기 접근 BLS 미지원, 읽기와 누적 동시 미지원(TI_ASSERT)

