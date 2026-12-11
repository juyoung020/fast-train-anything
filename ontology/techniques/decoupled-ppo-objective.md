# 행동 정책·근위 정책·현재 정책을 분리한 PPO 목적(오프폴리시 데이터용) (`decoupled-ppo-objective`)

- 분류: `training-loop`
- 병목: `correctness-risk`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- 근거: [docs/en/algorithms/async.md · Decoupled PPO Objective (use_decoupled_loss, recompute_logprobs)](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/async.md)
- 학습에 쓰는 법: 비동기·부분 롤아웃으로 생긴 오프폴리시 데이터를 클리핑 기준(근위 정책)과 IS 보정(행동 정책)으로 나눠 다룬다
- 함정: recompute_logprobs=true 필수(학습 엔진으로 로그확률 재계산)
- 함정: SAPO 등 최신 알고리즘과 충돌 가능

