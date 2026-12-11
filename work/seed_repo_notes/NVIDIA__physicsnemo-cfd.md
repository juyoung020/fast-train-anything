# NVIDIA/physicsnemo-cfd

- 분야: PhysicsNeMo로 학습한 ML 대리모델을 공학 CFD에 쓰는 도구 / 솔버 아님

## 속도 주장
- 하이브리드 초기화(포텐셜 유동 + DoMINO 예측을 OpenFOAM 초기값으로)는 README에 정량 속도 향상 없음

## 기능
- `physicsnemo/cfd/evaluation/benchmarks`: 점별 오차, 적분량, PDE 잔차로 대리모델 평가

## 의미
- GPU 최적화 기법 원천으로서는 가치 낮음. "ML 예측을 솔버 초기값으로" 아이디어만 참고
