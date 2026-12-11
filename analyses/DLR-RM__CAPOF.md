# DLR-RM/CAPOF

## 개요
GP 모방학습 정책 + GP 예측 분산 기울기로 시연 데이터 근처로 끌어오는 안정화 정책 + 목표 끌개를 상태 의존 가중으로 섞는 MoE 정책(RAS 2026 논문 코드). 순수 파이썬/NumPy.

## 속도 주장
없음.

## 기법
1. **분해/적용 분리** — `capof/gp_scikit.py::fit` 에서 `cholesky(K+σ²I)` 1회, `epistemic_gradient`·`epistemic_uncertainty` 는 `cho_solve` 만. `check_finite=False`.
2. **해석 기울기 일괄 계산** — RBF 공분산 기울기를 einsum 으로 질의점 n 개 동시.
3. **HPO 재개** — `bbo/run_bbo.py::_cmaes_optimize` 가 이전 trial 을 `CmaEsSampler(source_trials=...)` 에 넣어 warm start, skopt `gp_minimize` BO 도 선택 가능.

## 검증·측정
- `tests/` 단위 테스트, `examples/robomim/evaluate.sh` 성공률 통계.

## 반면교사
- 특이 사항 없음(`check_finite=False` 는 NaN 조용히 전파 가능).

## 출처
- https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/capof/gp_scikit.py
- https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/bbo/run_bbo.py
