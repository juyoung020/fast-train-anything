# nasa/SMCPy 분석

## 개요
NASA Langley HPCI 에서 만든 SMC(순차 몬테카를로) 베이지안 보정 패키지. 사용자가 `model(params)` 를 (입자, 파라미터) 배열 입력으로 짜면 입자 전체를 한 번에 평가한다. 병렬화는 numpy 벡터화 또는 mpi4py. commit 0dac0a7.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | README 는 "Parallelization through either numpy vectorization or mpi4py" 만 언급 |

## 기법
1. **입자 배치 평가 + 마스크 수락** — `smcpy/mcmc/vector_mcmc.py` `_perform_mcmc_step`. 제안·사전·우도를 전부 행렬로 계산, `np.where(rejected, inputs, new_inputs)` 로 수락. 학습에선 후보 파라미터를 개체 축으로 묶어 한 번에 시뮬.
2. **사전 0 후보 평가 생략** — `_eval_log_like_if_prior_nonzero`: 경계 밖 후보는 비싼 우도 평가에서 제외. 함정: 남은 행만 평가해 배치 크기가 바뀜(jit 백엔드면 재컴파일 위험, 추정).
3. **MPI 는 모델 평가만** — `parallel_vector_mcmc.py` `model_wrapper`: `array_split → scatter → model → allgather`. 난수·제안은 `rank_zero_output_only` 데코레이터로 rank 0 만.
4. **ESS 기반 적응 템퍼링** — `samplers.py` `AdaptiveSampler.optimize_step`: φ=1 로 바로 갈 수 있으면 가고, 아니면 `scipy.optimize.bisect` 로 ESS = target·N 이 되는 φ 를 찾음. `required_phi_list` 로 반드시 지나야 할 φ 보장, `min_dphi` 하한.
5. **시간 예산 스케줄** — `FixedTimeSampler`: 직전 단계 시간으로 2단계 뒤 시간을 외삽, 예산 95 % 를 넘길 것 같으면 φ=1 로 점프, 80 % 지점부터 log φ 를 선형 보간으로 끌어올림. `MaxStepSampler` 는 단계 수 상한판.
6. **수락률 기반 제안 폭** — `smc_metropolis`: 수락 < 30 % 면 cov/5, > 70 % 면 cov×2. 제안 공분산은 입자 가중 공분산(`Mutator.mutate`). 비 PSD 면 Higham 방식으로 음 고유값 0.
7. **로그 가중치 + 층화 재표집** — `particles.py` `_logsum`, `resampler_rngs.py` `stratified`.
8. **HDF5 단계 체크포인트** — `utils/storage.py` `HDF5Storage`, 재시작 시 φ 시퀀스 복원.

## 검증·측정
pytest 단위·통합(`tests/integration/test_parallel_evaluate.py` 병렬=직렬 대조), Geweke 진단 유틸. 벤치마크 없음.

## 반면교사
- `_logsum` 이 max 대신 전체 정렬.
- 시간 예산 외삽은 단계 비용이 일정하다는 가정.

## 출처
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/parallel_vector_mcmc.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/particles.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/resampler_rngs.py
