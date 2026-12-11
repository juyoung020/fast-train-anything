# gyuLee21/2026_AI_Pilot_Challenge-1st_Solution

## 개요
2026 AI Pilot Challenge(F-16 1:1 공중전, 16.67 ms 주기) 1위 해법이다. JSBSim F-16 을 C 코드로 생성하고 CUDA 로 포팅했다(FP64, 스레드 하나가 기체 하나). 그 위에 GPU PPO 와 PFSP 리그를 올렸다. 제출본은 정책에 CEM MPC 를 더한 하이브리드이고, MPC 는 C++ 축소 예측기를 쓴다.

## 속도 주장
| 항목 | 값 | 조건 |
|---|---|---|
| FDM 처리량 | 48 M env-step/s | RTX 3070 Ti, FP64, 262k env (0.8 M 기체-초/s) |
| 레지스터 상한 255→96 | 처리량 +24 %, 점유율 17→42 % | `tests/profile_regcap.py` |
| 관측·보상 융합 커널 | RL step 3.68 ms (기존 약 50 ms, 13.6×) | 4096 env |
| FP32 | FP64 대비 7.3× | 6 s 동안 43 ft 표류 → 채택 안 함 |

## 기법
- **codegen-from-model**: `cuda_fdm/gen/gen_c_fdm.py` 가 `f16_gen.cuh` 를 만든다(`__constant__ double` 표). 호스트 C 와의 차이는 0 ft.
- **register-cap-sweep** + **ptx-once-driver-jit-regcap**
  - `tests/cuda_rt.py` 는 NVRTC 로 PTX 를 한 번만 만든다.
  - 레지스터 상한은 `cuModuleLoadDataEx` 의 `CU_JIT_MAX_REGISTERS` 값만 바꿔 다시 로드한다.
  - 그래서 상한 값마다 NVRTC 재컴파일을 하지 않고도 스윕이 된다.
- **fused-obs-reward-reset**: `gen/obs_kernel.cu`. 결과를 CPU 구현과 1e-13 수준으로 대조한다(`tests/obs_reward_val.py`).
- **ic-pool-masked-reset**: `rl_env.py::_ensure_ic_pool` 은 초기조건 풀에서 gather 로 리셋한다. 함정은 첫 리셋에 `nonzero().tolist()` 가 남아 있다는 점이다.
- **staggered-episode-start**: `_staggered_warmup` 이 env 마다 0~255 스텝을 무작위로 미리 진행시킨다.
- **gpu-resident-rollout**: `ppo_gpu.py::_alloc_rollout_buffers`.
- **fma-control**: `--fmad=false` 로 호스트 결과와 비트 단위로 맞춘다.
- **cem-mpc-shifted-warm-start**: `planner.py::_shift_warm_start` 는 이전 평균과 표준편차를 한 정책 주기만큼 보간 이동해 다음 계획의 출발점으로 쓴다. 후보 시드는 기동 라이브러리에서 오고, 엘리트 평균·분산을 갱신한다.
- **compute-budget-profile-ladder**: `_adapt_profile` 은 계획 시간이 예산을 넘으면 더 가벼운 프로필로 내리고, 예산의 45 % 미만이면 다시 올린다.
- **latency-gated-model-size-search**: `MLP_SIZE_SEARCH.md`. 깊이를 먼저, 너비를 나중에 탐색한다. 1 CPU 스레드에서 p99 50 ms 미만, 최대 100 ms 미만을 통과한 크기만 후보로 남긴다.
- **hotloop-dead-compute-removal**: `tests/hotloop_val.py`.

## 검증·측정
- JSBSim 대비 6 s 기동 오차는 0.036 ft, GPU 대 호스트 C 는 0 ft 이다(`regression_test.py`).
- val_aero, val_fcs, finite_checks 와 rollout 유한성 테스트가 있다.
- 점유율은 `profile_kernel.py` 로 잰다.

## 반면교사
- FdmState 가 808 B 짜리 AoS 라 메모리 접근이 병합되지 않는다.
- 벤치 루프 안에 `states.copy_` 가 들어 있다.
- FP32 표류의 원인은 절대 ECI 좌표다. 추정: 상대 좌표로 바꾸면 FP32 를 쓸 수 있다.

## 학습에 쓰는 법
공중전 GPU 시뮬의 표준형이다. 순서는 생성 커널, 관측·보상 융합, GPU 리셋, 레지스터 스윕이다. 실시간 제출에는 지연 게이트를 둔 모델 크기 탐색과 예산 적응형 MPC 를 쓴다.

## 출처
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/profile_regcap.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/gen/obs_kernel.cu
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/rl_env.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/controllers/mpc/release/src/mpc/planner.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/MLP_SIZE_SEARCH.md
