# sandialabs/sdynpy

## 개요
Sandia 구조 동역학 라이브러리(모달 시험 처리, FRF, 유한요소 축소, 시험 시뮬). NumPy/SciPy 순수 파이썬. 학습 고속화와는 부분 관련 — 유연체 시뮬을 RL 환경에 넣을 때 모델 축소 아이디어.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **모달·부분구조 축소** — `core/sdynpy_system.py::reduce_guyan`(정적 응축 `-K_dd^{-1}K_da`), `reduce_craig_bampton`(경계 자유도+고정경계 모드), `reduce_dynamic`. 함정: Guyan은 고주파 손실.
2. **부분 고유해** — `eigh(K, M, subset_by_index, subset_by_value)`로 필요한 모드만.
3. **주파수 배치 선형풀이** — `signal_processing/sdynpy_frf.py::timedata2frf`: H1/H2/Hv 추정을 einsum 교차스펙트럼 + 배치 `np.linalg.solve`. `core/sdynpy_shape.py::compute_frf`는 모달 중첩을 einsum 'mo,mi,fm->oif' 한 줄로.
4. **선형계 상태공간 정확 적분** — `System.time_integrate`가 `scipy.signal.lsim` 사용.

## 검증·측정
- tests/ pytest. 성능 측정 없음.

## 반면교사
- 없음(성능 목표 저장소 아님).

## 출처
- https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py
- https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/signal_processing/sdynpy_frf.py
- https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_shape.py
