# 초기조건 풀을 미리 만들어 두고 끝난 env 만 인덱스 gather 로 리셋 (`ic-pool-masked-reset`)

- 분류: `training-loop`
- 병목: `host-sync`, `launch-overhead`, `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 6개

다른 이름: done 인 환경만 인덱스로 부분 리셋 + 기준신호 재표본 / 도메인 랜덤화를 리셋 파이프라인에 넣어 jit, NEXT_STEP 자동 리셋 / 부분 리셋을 고정 주소 bool 버퍼(torch↔warp 공유)에 마스크를 써넣고 캡처된 reset graph 재생 / 초기 ECM 복사본으로 리셋(ResetTo) / 초기 qpos/qvel 스냅샷 복원으로 리셋(재로딩 없음) / 초기조건 풀을 미리 만들어 두고 끝난 env 만 인덱스 gather 로 리셋

## 사례

### [Farama-Foundation/Gymnasium-Robotics](../../analyses/Farama-Foundation__Gymnasium-Robotics.md)

- 근거: [gymnasium_robotics/envs/robot_env.py · _reset_sim (mj_resetData + initial_qpos 복사 + mj_forward)](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/robot_env.py)
- 학습에 쓰는 법: 리셋 시 모델 재생성 대신 저장된 상태 복사
- 함정: 단일 스냅샷 하나 — 배치·마스크 리셋은 아님

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/envs/b747_vec_torch.py · ImprovedB747VecEnvTorch._reset_done](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/envs/b747_vec_torch.py)
- 학습에 쓰는 법: 자동 리셋 배치 환경에서 끝난 개체만 리셋하되, 완전 GPU 상주를 원하면 where 마스크 리셋으로 바꿔 동기화를 없앤다.
- 함정: torch.where(done) 와 numel() 검사, 신호 종류별 mask.sum().item() 은 호스트 동기화를 만든다(_sample_reference_for_indices)

```
idx = torch.where(done)[0]
if idx.numel() == 0:
    return
self.state[idx] = self._x0
self._sample_reference_for_indices(idx)
```

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/SimulationRunner.cc · entityCompMgr.ResetTo(this->initialEntityCompMgr)](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc)
- 학습에 쓰는 법: 월드 재로딩 대신 초기 상태 스냅샷 복원

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py · Simulator.reset](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py)
- 학습에 쓰는 법: 자동 리셋은 마스크 버퍼에 쓰고 고정 graph 를 재생, 리셋 env 수와 무관하게 같은 launch.
- 함정: 버퍼 주소가 바뀌면 graph 가 낡은 주소를 읽음 — data_ptr 단언으로 방지

```
if env_mask is None: self._reset_bool[:] = True
else: self._reset_bool[:] = env_mask
assert self._reset_bool.data_ptr() == self._reset_wp_array.ptr
wp.capture_launch(self._graph_captures["reset_data"])
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/rl_env.py · _ensure_ic_pool](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/rl_env.py)
- 학습에 쓰는 법: 리셋을 GPU 안에서 gather 로 처리해 rollout 중 호스트 왕복 제거.
- 함정: 첫 리셋은 아직 nonzero().tolist() 호스트 동기화가 남아 있음

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [crazyflow/envs/drone_env.py · DroneEnv (append_fn(reset_pipeline, reset_randomization), _marked_for_reset, AutoresetMode.NEXT_STEP)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/envs/drone_env.py)
- 학습에 쓰는 법: 리셋·랜덤화를 장치 위 jit 함수로 묶어 벡터 env 리셋 때 호스트 개입을 없앤다.

