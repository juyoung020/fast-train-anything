# SMTorg/smt

## 개요
대리모델 툴박스(별 930). 학습 고속화 관점: 비싼 평가(학습·시뮬)를 대리모델로 대체할 때 GP 학습 자체를 빠르고 안정적으로 하는 기법들.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **KPLS** — `surrogate_models/kpls.py`: PLS 주성분으로 하이퍼파라미터 수 축소.
2. **촐레스키 GLS 우도** — `krg_based/likelihood_eval.py::evaluate`: chol→solve_triangular→경제형 QR, rcond 검사, 실패 시 nugget 안내.
3. **LHS 다중 시작** — `krg_based.py::_optimize_hyperparam`, Cobyla 실패 시 최고 기록.
4. **희소 GP** — `sgp.py` FITC/VFE.
5. **다충실도 크리깅** — `applications/mfk.py`.
6. **선택 JIT 백엔드** — `rmts_backend.py` numba `njit(cache=True, parallel=True)` + `prange`, JAX는 `lru_cache`로 컴파일 함수 보관.
7. **입력 해시 캐시** — `utils/caching.py::cached_operation`.

## 검증·측정
- 모델별 tests/, 백엔드 일치 테스트.

## 반면교사
- 의존성 없을 때 조용히 numpy 대체 — 성능 재현성 저하.

## 출처
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/likelihood_eval.py
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/kpls.py
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/rmts_backend.py
- https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/utils/caching.py
