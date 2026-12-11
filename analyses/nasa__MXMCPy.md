# nasa/MXMCPy

## 개요
다충실도 몬테카를로(MFMC, MLMC, ACV-IS/MF/RD 계열) 표본 배분 최적화 라이브러리. 비싼 고충실도 모델 평균을 싼 모델의 상관을 이용해 같은 비용에서 더 낮은 분산으로 추정.

## 속도 주장
없음(README: "leveraging faster, low-fidelity models for speedup" 서술뿐).

## 기법
1. **MFMC 닫힌 꼴 배분** — `mfmc.py::_calculate_sample_ratios`, 일관성 조건 `_model_indices_are_consistent`.
2. **autograd 기울기** — `acv_optimizer.py::_compute_objective_function` 에서 torch `variance.backward()` → SLSQP `jac=True`.
3. **SLSQP → Nelder-Mead 2단계** — `util/generic_numerical_optimization.py`.
4. **모델 부분집합 선택** — `model_selection.py`.

학습 활용: 정밀 시뮬 평가 비용이 클 때 근사 시뮬을 제어 변량으로 써서 정책 평가 분산 감소(시뮬-투-리얼 다충실도 평가).

## 검증
- `tests/unit` 단위 테스트.

## 출처
- https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/mfmc.py
- https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/approximate_control_variates/acv_optimizer.py
- https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/util/generic_numerical_optimization.py
