# gyuLee21/2026_AI_Pilot_Challenge-1st_Solution (2026 AI Pilot Top Gun Challenge 1위)

- 분야: 고정익 / JSBSim F-16 CUDA 포팅 + PPO 리그 셀프플레이
- 라이선스: 없음

## 무엇을 시뮬레이션하나
- 대회용 JSBSim v1.0.0 F-16: 공력 계수 40개, 10채널 FCS, F100 엔진, 표준대기
- ECI 좌표 + WGS84 J2 중력 (둥근 지구)
- 적분: 쿼터니언·각속도 Euler, 위치 AB3, 속도 AB2
- 물리 주기 **60 Hz** (`cuda_fdm/gen/fdm.cuh`의 `FDM_DT 1/60`)

## 속도 주장
| 항목 | 값 |
|---|---|
| 원문 | "48 M env-steps/s" (`cuda_fdm/README.md`) |
| 장비 | RTX 3070 Ti |
| 배치 | 262k |
| 정밀도 | FP64 (기본) |
| 한 스텝 | 측정 스크립트 `tests/profile_kernel.py`가 `nac/dt` = **비행기 수 × 60 Hz 스텝**을 셈 → 비행기 1대의 60 Hz 스텝 1개 |
| 비행 시간 환산 | 48 M / 60 = **0.8 M 기·초/s** |
| FP32 옵션 | FP64보다 7.3배 빠르다고 적음(65k기, action repeat 4) → 비행 시간 약 6 M/s (추정) |
| 학습 루프 | 같은 학습 작업 180 s → 2 s (약 90×) |
| 정확도 | 6초 기동 후 원본 대비 위치 오차 0.036 ft |

주의: 3070 Ti는 FP64가 FP32의 1/64 속도라 우리(5070 Ti, FP32)와 같은 조건이 아님.

## 속도를 낸 방법
- `gen/fdm_kernel.cu` `fdm_step_batch`: 스레드 1개 = 비행기 1대, 상태는 **AoS** 구조체 `FdmState`(808 B)를 통째로 로드
- `tests/cuda_rt.py`:
  - `--fmad=false`
  - **`CU_JIT_MAX_REGISTERS` = 96으로 레지스터 상한** → occupancy 17 % → 42 %, 처리량 +24 % (`tests/profile_regcap.py`)
  - `to_fp32()`: 검증된 FP64 소스를 정규식으로 FP32로 변환
- 테이블 보간: 선형 탐색 `while` 루프 (`fdm.cuh` `table1d/2d`)
- **관측·보상·종료·자동 리셋을 NVRTC 커널 하나로 융합** (`gen/obs_kernel.cu`), 롤아웃·GAE·PPO 업데이트 모두 GPU 텐서
- 정책: actor/critic Tanh MLP, 4채널 × 21칸 이산 행동, 상대 0.5 s 뒤·자신 1 s 뒤 위치를 맞히는 보조 머리(추론 때 제거)

## 검증
- CPU JSBSim으로 6초 기동 golden 궤적 기록 → 비교 (위치 오차 0.036 ft)
- `tests/regression_test.py` 허용 오차 회귀 검사, 모듈별 `val_aero`, `val_fcs`, `val_accel`
- GPU 리그 결과를 대회 DLL로 CPU 맞대결해 교차 확인

## 주의할 점
- 측정 루프 안에 `states.copy_(states0)`가 있어 커널 시간 외 값이 섞임
- AoS 로드라 메모리 접근이 coalesced 되지 않음
- FP32에서는 ECI 절대좌표 때문에 6초에 43 ft 위치가 흐름 → 원점 기준 상대좌표 필요

## 추가 수치·기법 (기법 보강 조사)
- **레지스터 상한 스윕** `tests/profile_regcap.py`: None/144/128/112/96/88 상한별 레지스터 수·스필(local bytes)·occupancy·처리량 표 출력. 기본값 `DEFAULT_MAX_REGISTERS={"fp64":96,"fp32":128}` (`gpu_env.py`). FP64 커널은 상한 없이 255 레지스터 → occupancy 17 %. 상한 96으로 42 %, 처리량 +24 %(하위 스텝 1), +12 %(하위 스텝 4)
- **관측·보상 융합 효과**: RL 한 스텝(4,096 env) 3.68 ms vs PyTorch 연산판 약 50 ms → **13.6배** (`gen/obs_kernel.cu` `advance_kernel`, `build_obs_kernel`, `init_reward_kernel`, env 1개 = 스레드 1개). CPU 참조와 1e-13까지 대조 (`tests/obs_reward_val.py`)
- **초기조건 풀 gather 리셋** (`rl_env.py::_ensure_ic_pool`): 풀 (P,2,101)을 한 번 업로드 후
  ```python
  pick = torch.randint(0, self.ic_pool_size, (self.nenv,), device=self.device)
  new_states = self.ic_pool[pick].reshape(self.nac, STATE_N)
  self.sim.states.copy_(torch.where(mac, new_states, self.sim.states))
  ```
  단 첫 reset 경로에 `nonzero().tolist()`(호스트 동기화)가 남아 있음
- **에피소드 위상 엇갈림** `reset(stagger=True, max_stagger_steps=256)` → `_staggered_warmup`, 무작위 행동 워밍업 중엔 관측 계산 생략
- **GPU 상주 롤아웃 버퍼** `ppo_gpu.py::_alloc_rollout_buffers(T)`: 롤아웃·GAE·업데이트·상대 정책 추론 전부 GPU
- **미사용 연산 제거 계약 테스트** `tests/hotloop_val.py`: `actor_rollout_step`이 `actor_step`과 샘플·logprob·RNG가 같으면서 엔트로피는 계산 안 함을 `patch(..., side_effect=AssertionError)`로 검증
- **occupancy 프로파일러** `tests/profile_kernel.py`: `cuFuncGetAttribute`(레지스터·local·const 크기), `cuOccupancyMaxActiveBlocksPerMultiprocessor`, 비행기 수 × 블록 크기 스윕
- 상수는 `gen/gen_c_fdm.py`가 `f16_gen.cuh`("AUTO-GENERATED")로 생성, `__constant__ double`
- `cuda_rt.py`가 ctypes로 NVRTC·driver API 직접 호출, torch 동봉 NVRTC 사용
