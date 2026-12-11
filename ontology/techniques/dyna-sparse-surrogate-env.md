# 실제 환경 데이터로 SINDy 동역학·보상 모델을 주기적으로 재적합하고 정책은 대리 환경에서 학습(Dyna) (`dyna-sparse-surrogate-env`)

- 분류: `model-reduction`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 실제 CFD 에피소드와 SINDy 대리 시뮬 단계를 번갈아(실제 1 대 대리 5) / 실제 환경 데이터로 SINDy 동역학·보상 모델을 주기적으로 재적합하고 정책은 대리 환경에서 학습(Dyna)

## 사례

### [nzolman/SINDy-RL_3DAirfoil](../../analyses/nzolman__SINDy-RL_3DAirfoil.md)

- 근거: [train.py · current_phase ('sindy_simulation' | 'real_environment'), sindy_phases_per_real_episode](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/train.py), [configs/config_naca0012_3D_Re1000_ppo.yaml · sindy_phases_per_real_episode: 5, num_sim_substeps_per_actuation: 640](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/configs/config_naca0012_3D_Re1000_ppo.yaml), [utils_train.py · extend_off_policy_buffer_and_retrain_sindy](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/utils_train.py)
- 학습에 쓰는 법: 실제 시뮬 한 에피소드마다 대리 모델로 여러 번 정책을 갱신하고 새 데이터로 대리 모델을 재적합한다.
- 함정: 제어 1회당 CFD 640 하위 스텝 — 실제 단계가 극히 비쌈

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- 근거: [sindy_rl/dyna.py · DynaSINDy (collect_data, fit_dynamics, fit_rew, train_algo, update_surrogate)](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dyna.py), [sindy_rl/env.py · BaseSurrogateEnv](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/env.py), [sindy_rl/config_templates/dyna_cart.yml · dyn_fit_freq: 10, n_models: 20, bagging: True, threshold: 7.0e-3](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/config_templates/dyna_cart.yml)
- 학습에 쓰는 법: 비싼 시뮬(CFD 등)에서 정책을 직접 학습하는 대신 희소 다항식 대리 동역학에서 대부분의 업데이트를 하고 실제 시뮬은 데이터 수집·검증에만 쓴다.
- 함정: 대리 모델이 유한 시간에 발산 가능 — upper_bound 1e6 초과 시 ValueError, 앙상블 검증으로 안전 멤버만 사용
- 함정: 연속 시간 모델의 영차 유지 적분은 빠르지만 정확도 낮고 발산 가능성 증가(docstring)

