# the-dual-space/pysamoo

## 개요
pymoo 알고리즘을 대리모델(Kriging/RBF, ezmodel)로 감싸 비싼 평가를 줄이는 프레임워크. PSAF/GPSAF/SSANSGA2/BO/TuRBO/ParEGO/EHVI/KRVEA 등. `docs/PERFORMANCE.md`가 비용 구조를 실측으로 정리한 것이 핵심 가치. relevance: partial (HPO·비싼 시뮬 평가 절약).

## 속도 주장
| 항목 | 값 | 출처 |
|---|---|---|
| BO model_selection 끄기 | 세대당 2.57 s → 0.31 s, ~6–7배 | docs/PERFORMANCE.md |
| ModelSelection.do 비중 | 실행시간 ~87%, 세대당 121회 Kriging 적합 | 같음 |
| ModelSelection.do 1회 | archive 30: 2.8 s / 90: 10.7 s / 170: >115 s | 같음 |
| GPSAF Kriging vs RBF | 30.3 s vs 2.0 s (IGD 0.038 vs 0.282, NSGA2 0.846) | docs/BENCHMARKING.md |
| 알고리즘 1 반복 | PSAF 0.27 s, GPSAF 0.58 s, SSANSGA2 1.16 s | docs/PERFORMANCE.md |

## 기법
1. **대리모델 선행 탐색** (`gpsaf.py::_infill_alpha/_infill_beta`): alpha 토너먼트 + 대리모델 위 beta 세대 진행 후 진짜 평가. PSAF 는 대리모델 r2 와 rho_min 하한으로 치환 확률 조절.
2. **아카이브 상한** (`GPSAF._doe`): n_max_doe 초과 시 LHS 중심에 최근접 군집 → 군집당 1개 + 현 개체군·최적해. O(n³) 적합을 상한.
3. **모델 선택 상각**: 끄기 또는 k 세대마다.
4. **예산 맞춤 대리모델**: 작은 예산은 RBF.
5. **비용 분해 진단**: 적합(O(n³))·모델 선택(곱셈)·획득 탐색(부차 ~13%).
6. **성능 회귀 테스트** (`tests/test_performance.py`): "baseline 의 절반 미만" 큰 여유 부등식 + 느슨한 golden.

## 검증·측정
golden JSON, 재현성 테스트, `benchmark/core.py` 시나리오×문제×시드 격자, 데모는 180 s 상한.

## 반면교사
- 군집 LHS 에 시드 미전달 → n_max_doe 넘은 뒤에만 재현 불가.
- 의존성 고정 버전이 numpy/matplotlib 제거 API 에 깨짐.

## 학습에 쓰는 법
HPO 반복이 길어질 때 GP 관측 수 상한, 모델·설정 재선택은 주기적으로, 품질+시간을 5 시드로 비교.

## 출처
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/BENCHMARKING.md
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/gpsaf.py
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/psaf.py
- https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/tests/test_performance.py
