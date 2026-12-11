# 부트스트랩 SINDy 앙상블(20개) + 검증 데이터 MSE 로 발산 멤버 제외, 평균/중앙값/무작위 계수 선택 (`bagged-ensemble-validation`)

- 분류: `verification`
- 병목: `correctness-risk`, `sample-efficiency`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: bagging SINDy 앙상블 20개(동역학·보상) / 부트스트랩 SINDy 앙상블(20개) + 검증 데이터 MSE 로 발산 멤버 제외, 평균/중앙값/무작위 계수 선택

## 사례

### [nzolman/SINDy-RL_3DAirfoil](../../analyses/nzolman__SINDy-RL_3DAirfoil.md)

- 근거: [sindy/dynamics.py · EnsembleSINDyDynamicsModel](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/sindy/dynamics.py), [configs/config_naca0012_3D_Re1000_ppo.yaml · bagging: true, n_models: 20](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/configs/config_naca0012_3D_Re1000_ppo.yaml)
- 학습에 쓰는 법: 대리 모델 불확실성을 앙상블로 다룬다.

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- 근거: [sindy_rl/dynamics.py · EnsembleSINDyDynamicsModel.validate_ensemble, set_median_coef_, set_rand_coef_](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dynamics.py)
- 학습에 쓰는 법: 학습된 대리 동역학을 롤아웃마다 무작위 앙상블 멤버로 바꿔 모델 오차 착취를 줄이고, 발산 멤버는 미리 걸러낸다.

```
self.model.optimizer.coef_ = np.median(coef_list, axis=0)
```

