# ImperialCollegeLondon/sharpy

## 개요
고세장비 항공기 비선형 공탄성 시뮬(파이썬 프레임워크 + C++ UVLM, Fortran xbeam 서브모듈). 학습 관점 가치는 "큰 선형화 모델 → 수십 상태 ROM" 도구 묶음.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **네이티브 핫루프 + ctypes** — `aero/utils/uvlmlib.py` libuvlm, `NumCores` 옵션.
2. **저랭크 제곱 Smith 균형절단** — `rom/utils/librom.py::low_rank_smith`: `AT=AT@AT`로 A^(2^k) 누적, 매 반복 SVD 절단(tolSVD). `balfreq`는 Gauss-Legendre/사다리꼴 가중으로 주파수 제한 그라미안.
3. **Krylov 모멘트 매칭** — `rom/krylov.py`: one_sided/dual_rational/mimo_rational Arnoldi, 불안정 시 `restart_arnoldi`로 r-1.
4. **LU 재사용** — `linear/src/linuvlm.py` `lu_factor(A0)` 후 여러 `lu_solve`.
5. **혼합 dense/sparse** — `linear/src/libsparse.py`, `use_sparse=True` 기본.
6. **JAX 구속 야코비안** — `structure/utils/lagrangeconstraintsjax.py` jacfwd/jacrev 선택.

학습에 쓰는 법: 공탄성 기체 RL 환경은 선형화+균형절단 ROM을 환경 동역학으로 쓰면 스텝당 비용이 상태 수십 개짜리 행렬곱이 된다(추정).

## 검증·측정
- `tests/linear/rom/` ROM 정확도 테스트, `balfreq_profiling`.

## 반면교사
- 구판 함수 병존(`balreal_iter_old`) — 어떤 경로가 기본인지 혼란.

## 출처
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/krylov.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/linuvlm.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/aero/utils/uvlmlib.py
- https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/structure/utils/lagrangeconstraintsjax.py
