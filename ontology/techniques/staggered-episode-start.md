# 에피소드 위상 엇갈림 (`staggered-episode-start`)

- 분류: `training-loop`
- 병목: `load-imbalance`, `sample-efficiency`
- 사용 저장소: 1개

다른 이름: 에피소드 시작 시각을 최대 256 스텝 엇갈려 리셋이 한꺼번에 몰리지 않게

## 사례

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/rl_env.py · RlEnv._staggered_warmup](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/rl_env.py)
- 학습에 쓰는 법: 동시 리셋 몰림과 배치 내 상관을 줄인다.

