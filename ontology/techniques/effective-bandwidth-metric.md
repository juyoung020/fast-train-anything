# 읽기·쓰기 바이트 선언으로 GB/s와 피크 대비 %를 자동 계산 (`effective-bandwidth-metric`)

- 분류: `diagnose`
- 병목: `measurement-error`, `memory-bandwidth`
- 사용 저장소: 5개

다른 이름: GFLOPS 대신 이론 대역폭 대비 %로 메모리 한계 커널 평가 / T_eff = A_eff / t_it (A_eff = 2×갱신 필드 + 고정 필드, 재계산 가능한 필드는 제외) 를 memcopy 상한과 비교 / 모델 메모리 처리량(필수 바이트/시간)을 정격 대비 % 로 보고 / 유효 대역폭(읽고 쓴 바이트/시간)과 이론 최대 대역폭 동시 출력 / 읽기·쓰기 바이트 선언으로 GB/s와 피크 대비 %를 자동 계산

## 사례

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- 근거: [media/2025-07-10-membound-sol.md · Memory throughput](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- 학습에 쓰는 법: 리덕션·정규화 커널 목표는 정격 HBM 의 85~90%

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- 근거: [matvec/README.md · Achieves 78.114754 % of peak Memory Bandwidth (cuBLAS)](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/matvec/README.md)
- 학습에 쓰는 법: 환경 스텝·GEMV 커널 목표치 설정
- 함정: cuBLAS SGEMV도 이론 대역폭 78% — 목표치를 100%가 아니라 실측 memcpy 상한으로

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- 근거: [nvbench/state.cuh · add_global_memory_reads, add_global_memory_writes](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/state.cuh)
- 학습에 쓰는 법: 메모리 바운드 환경 커널이 HBM 피크의 몇 %인지 바로 확인

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- 근거: [include/profile_utils.cuh · compute_effective_bandwidth / print_device_info (Peak Bandwitdh)](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/profile_utils.cuh), [https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ · 9.2.2 Effective Bandwidth Calculation](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- 학습에 쓰는 법: 환경 스텝 커널마다 유효 대역폭/이론 대역폭 비율로 메모리 한계까지 남은 여지를 본다

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- 근거: [docs/src/miniapps.md · Performance metric (T_eff)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/docs/src/miniapps.md)
- 학습에 쓰는 법: 환경 스텝 커널의 '꼭 필요한 바이트/시간'을 memcopy 상한과 비교해 남은 여지를 판단.
- 함정: FLOP/s 는 대역폭 한계 코드에서 오해를 부른다.

