# su2code/SU2

commit `2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf` · LGPL-2.1 · C++/CUDA (MPI, OpenMP, CoDiPack) · relevance: core

## 개요
다물리 CFD·형상 최적화 스위트(이산 adjoint). 거대 저장소라 `Common/include/parallelization`, `Common/include/linear_algebra`, `Common/src/linear_algebra`(CPU·GPU), `Common/include/toolboxes/graph_toolbox.hpp`, `SU2_CFD/include/solvers/CFVMFlowSolverBase.inl`, `TestCases/` 를 골라 읽었다.

## 속도 주장
저장소 안 수치 없음.

## 기법 — 스레드·동기화 줄이기
### 1. 간선 색칠 / reducer 전략 (graph-coloring-partitions, 새 기법)
- 병목: 유한체적 간선 루프가 두 끝점에 플럭스를 흩뿌릴 때 스레드 경합.
- `graph_toolbox.hpp` `colorSparsePattern<Color_t, MaxColors=255, MaxMB=128>(pattern, groupSize, includeOuterIdx, balanceColors)` — 그리디 색칠, 같은 색 안의 그룹끼리 공유 점 없음. FVM 간선, FEM 요소, 행렬 행 모두 색칠 가능.
- `CFVMFlowSolverBase.inl` `HybridParallelInitialization`: 예상 병렬 효율 < `COLORING_EFF_THRESH` 이면 reducer(간선 루프에서 플럭스를 간선 배열에 저장 → 점 루프 `SumEdgeFluxes` 로 합산 + 행렬 대각 설정), reducer일 땐 색 1개로 강제. 이산 adjoint에선 reducer가 비싸 그룹 크기를 줄여서라도 색칠 유지. MPI 랭크별 사용 여부·최소 효율·최대 색 수를 리듀스해 출력.
- 함정: 색 균형은 지역성 악화(기본 false).

### 2. atomic compare 리덕션 (atomic-compare-minmax, 새 기법)
`omp_structure.hpp` `atomicMax/atomicMin` — OpenMP 5.1 `atomic compare`, 미지원·비산술(AD) 타입·nvcc 호스트 패스는 critical. `atomicAdd` 도 산술형은 atomic.

### 3. 청크 계산 (chunked-static-schedule, 새 기법)
`computeStaticChunkSize(total, threads, maxChunk)`, `parallelCopy/parallelSet` static 2048.

## 기법 — CPU 수치
### 4. 휴대형 SIMD (portable-simd-wrapper, 새 기법)
`vectorization.hpp` `Array<Scalar, N>` 정렬 배열 + 표현식 템플릿. 역방향 AD에서는 N=1("larger sizes increase the pre-accumulation time with no performance benefit").

### 5. 혼합 정밀도 선형 풀이 (mixed-precision-refinement)
`code_config.hpp` `su2mixedfloat = float` (USE_MIXED_PRECISION). `CSysSolve.hpp` 가 `LinSysSol_tmp.PassiveCopy` 로 정밀도 변환.

### 6. Krylov 재활용 (krylov-subspace-recycling, 새 기법)
`CSysSolve.cpp` `FGCRODR_LinSolverImpl`, deflation 크기 = `Linear_Solver_Restart_Deflation`. FGMRES와 작업공간 공유 시 deflation 리셋.

## 기법 — GPU (`Common/src/linear_algebra/CSysMatrixGPU.cu`)
### 7. 블록당 여러 행 (batched-rows-per-block-spmv, 새 기법)
nVar≈4~6이라 행 하나당 블록이면 워프 대부분이 놀고 점유율이 DRAM 대역폭 한계 전에 막힘 → 목표 128 스레드, `rowsPerBlock = 128 / nVar`, `threadIdx → (row, var)`. Jacobi 적용도 같은 매핑으로 coalescing 간격 nVar²→nVar.

### 8. 색칠 ILU + 레벨 삼각풀이 (colored-iterative-ilu-level-trsv, 새 기법)
분해: 의존 그래프 독립집합 색 단위 1 launch, 여러 스윕으로 정확 고정점에 수렴. 삼각풀이: 레벨 순서 1회로 정확. 행 하나 = 블록 하나, 공유메모리.

### 9. CUDA Graph 갱신 (cuda-graph-capture)
ILU 스윕 시퀀스를 `cudaStreamBeginCapture(aux_stream)`, `InstantiateOrUpdateGraph` 가 토폴로지가 같으면 `cudaGraphExecUpdate` 로 인자만 교체(매번 인스턴스화는 launch보다 비싸다고 주석).

### 10. int8 양자화 SpMV (int8-block-quantized-spmv, 새 기법)
행별 uint8 스케일 + int8 값, `EncodeQuantRow` 를 CPU·GPU 공유, 4개 묶음 언팩.

### 11. GPU 진입 타입 제한 (gpu-capability-type-gate, 새 기법)
`SU2_ENABLE_CUDA_KERNELS` = CUDA && !forward AD, 역방향 AD 활성 타입은 호스트에 남김.

## 검증·측정
- `TestCases/TestCase.py`: 마지막 반복 test_vals 를 tol 로 비교(aarch64 별도 값), serial/parallel/hybrid/AD 회귀.
- MMS: `Common/include/toolboxes/MMS/*`.
- Tracy 존(`SU2_ZONE_SCOPED`).

## 반면교사
- GPU 함수마다 존 계측용 `cudaStreamSynchronize` — 계측 정확도는 얻지만 호스트·장치 겹침이 사라진다(운영 경로와 분리 권장, 추정).

## 출처
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/toolboxes/graph_toolbox.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/SU2_CFD/include/solvers/CFVMFlowSolverBase.inl
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/omp_structure.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/vectorization.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/code_config.hpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysSolve.cpp
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu
- https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/TestCases/TestCase.py
