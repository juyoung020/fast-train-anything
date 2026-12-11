# jxjo/AirfoilEditor 분석

## 개요
Python/PyQt6 기반 익형(airfoil) 뷰어·편집기·최적화 GUI 애플리케이션. Bezier/B-Spline/CST-Kulfan 형상 편집과 Xoptfoil2 최적화 UI를 제공하며, 버전 5부터 순수 NumPy로 내장한 NeuralFoil 신경망 대리모델과 다중 Re 배치 추론, XFOIL 디스크 캐시·거친 Re 격자 보간을 도입해 대화형 폴라 분석 속도를 크게 끌어올렸다. relevance: partial.

## 속도 주장
| 방식 | 폴라 유형 | 소요 시간 | 출처 |
|---|---|---:|---|
| XFOIL (`worker` 비동기 백그라운드) | T1/T2 | ~1–5 s | `README.md` |
| NeuralFoil (순수 NumPy 동기 추론) | T1 (고정 Re) | ~10 ms (100–500x) | `README.md` |
| NeuralFoil (순수 NumPy 동기 추론) | T2 (일정 양력) | ~100 ms | `README.md` |

## 기법
- **신경망 대리모델 + 마할라노비스 신뢰도 게이트 (`neural-surrogate-solver-replacement`)**: `core_api.py`가 8+8 CST-Kulfan 파라미터와 받음각·Re를 순수 NumPy MLP로 추론하고, 25차원 학습 잠재공간에 대한 제곱 마할라노비스 거리로 OOD 신뢰도를 감점한 뒤 `MIN_CONFIDENCE=0.5` 미만 점을 마스킹한다.
- **다중 Re 벡터화 배치 추론 (`multi-re-vectorized-surrogate-batch`)**: `nf_driver.py`의 `get_polar_data_sets`가 `t1_batch_key`가 일치하는 여러 레이놀즈 수 폴라를 `np.tile`/`np.repeat`로 하나의 `(N_re * N_alpha, 25)` 행렬로 묶어 단일 추론 호출로 처리한 뒤 슬라이스로 복원한다.
- **온시동 연속법 T2 스윕 (`warm-started-continuation-sweep`)**: `_predict_T2`가 직전 수렴 받음각을 다음 `cl_target`의 초기값으로 넘기고, 최초 실패 시 냉시동 재시도 없이 중단한 뒤 `[last_cl, failed_cl]` 경계만 세분화한다.
- **가중치 사전 적재 (`eager-npz-weight-preload`)**: `core_api.py`가 임포트 시점에 `.npz` 가중치와 입력 분포 공분산 역행렬을 메모리에 올려 추론당 디스크 I/O를 없앤다.
- **거친 Re 격자 캐시 보간 (`coarse-re-grid-polar-interp`)**: `polar_set.py`가 로그 간격 `RE_GRID_T2`(10k~3.2M)에서 XFOIL 폴라를 디스크에 파일 캐시하고 임의 Re는 인접 격자 사이를 보간한다.

## 검증·측정 방법
자동화된 수치 검증 스위트는 보이지 않으며, UI 로그(`time.perf_counter`)로 NeuralFoil 추론 시간을 ms 단위로 출력하고 마할라노비스 신뢰도로 OOD를 걸러낸다.

## 반면교사
- `core_api.py`가 임포트 시 8개 크기(`xxsmall`~`xxxlarge`)의 `.npz`를 전부 즉시 로드해 미사용 모델 메모리와 시작 지연을 유발한다.
- 매 `get_aero_from_kulfan_parameters` 호출마다 딕셔너리 키 문자열 파싱으로 `layer_indices`를 정렬하고, 대칭성 강제를 위한 `x`와 `x_flipped`를 하나의 배치로 합치지 않고 `net()`을 두 번 호출한다.

## 출처
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/README.md
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/polar_set.py
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/match_runner.py
