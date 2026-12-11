# google/vizier

## 개요
Google Vizier 의 오픈소스판. 기본 설계자 VizierGPBandit 은 JAX GP(ARD 다중 재시작·앙상블) + Eagle(반딧불이) 벡터화 획득 최적화. 성능 장치: 형상 버킷 패딩으로 jit 재컴파일 억제, 획득 최적화 루프 전체를 lax.fori_loop 로 jit, GP 예측 사전계산, 사전 GP 전이학습.

## 기법
1. **형상 버킷 패딩 (shape-bucket-padding)**: 시행 수·특징 차원을 2^k 또는 10의 배수로 패딩 + 마스크. 시행이 하나 늘 때마다 재컴파일하지 않음.
2. **벡터화 획득 최적화 (vectorized-acquisition-local-search)**: suggest(배치 25)→score→update 를 fori_loop 안에서 최대 75,000 평가. 패딩 차원은 매 단계 0 으로 마스크.
3. **ARD 다중 재시작+앙상블 (multistart-lhs-hyperparam)**.
4. **예측 사전계산 (gp-predictive-precompute)**: `eqx.filter_jit(model.precompute_predictive)`.
5. **전이학습 (warm-start-hpo-from-previous-trials)**: 사전 GP + 잔차 GP, combine_predictions_with_aux.
6. **시드 시행 (space-filling-initial-design)**: 중심점 → 준무작위.

## 학습에 쓰는 법
자라는 배열을 jit 하는 모든 코드(리플레이 버퍼 크기, 가변 개체 수)에 버킷 패딩 + 마스크 패턴을 그대로 적용.

## 출처
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/pyvizier/converters/padding.py
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/optimizers/vectorized_base.py
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp/transfer_learning.py
