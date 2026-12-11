# NeuroDiffGym/neurodiffeq 분석 (relevance: partial)
PyTorch 신경망 미분방정식 풀이. 커밋 `df47923`. 속도 주장 없음.

## 기법
1. **하드 제약 재매개화** `neurodiffeq/conditions.py::IVP.enforce` 등 — `u0 + (1-e^{-(t-t0)})·N(t)` 로 조건 손실 제거.
2. **지터 콜로케이션** `generators.py::Generator1D` — 등간격/체비쇼프 + 간격/4 정규 잡음.
3. **Hypersolver** `hypersolver/hypersolver.py` — 저차 큰 스텝 적분기의 국소 오차를 `h^(p+1)` 정규화해 FCNN(32,32)이 학습, 풀이 때 보정.

## 학습에 쓰는 법
출력 제약을 구조로 강제, 시뮬 큰 dt + 학습 보정으로 스텝 비용 절감.

## 반면교사
`DiscreteSolution1D.__call__` 이중 파이썬 루프 보간.

## 출처
- https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/conditions.py
- https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/generators.py
- https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/hypersolver/hypersolver.py
