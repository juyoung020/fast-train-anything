# 고차원 센서 관측을 POD(SVD) 몇 모드(설정 2개)로 투영해 대리 동역학·정책 입력으로 (`pod-observation-compression`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nzolman/SINDy-RL_3DAirfoil](../../analyses/nzolman__SINDy-RL_3DAirfoil.md)

- 근거: [utils_train.py · setup_pod_preprocessing (U_pod, n_modes)](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/utils_train.py), [pod_sindy_utils.py · POD coefficients: (time_steps, n_modes)](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/pod_sindy_utils.py)
- 학습에 쓰는 법: 유동장·이미지 같은 고차원 관측을 선형 POD 계수로 줄여 대리 모델 식별을 가능하게 하고 정책 입력을 작게 만든다.
- 함정: 모드 수가 너무 적으면 제어에 필요한 정보 손실

