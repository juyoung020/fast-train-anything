# ray tune PBT 로 Dyna 학습 하이퍼파라미터를 학습 중 탐색 (`population-based-training`)

- 분류: `hyperparameter-optimization`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- 근거: [sindy_rl/pbt_dyna.py · PBT Dyna 실행](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/pbt_dyna.py), [sindy_rl/config_templates/dyna_swimmer_pbt.yml · PBT 설정](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/config_templates/dyna_swimmer_pbt.yml)
- 학습에 쓰는 법: 여러 학습을 동시에 돌리며 성적 나쁜 trial 을 좋은 trial 의 가중치·설정 변형으로 교체한다.
- 함정: CPU 수보다 trial 이 많으면 직렬 실행(README)

