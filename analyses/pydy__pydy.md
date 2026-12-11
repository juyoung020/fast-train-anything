# pydy/pydy

## 개요
SymPy 다물체 동역학 → 수치 우변 함수 생성기. "모델에서 코드 생성" 계열의 고전적 사례.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | 벤치 스크립트만 |

## 기법
1. **C+Cython 생성** — `codegen/cython_code.py`, `c_code.py`; lambdify·symjit 대안.
2. **CSE** — `codegen/matrix_generator.py::_generate_cse`.
3. **기호 LU 인라인** — `ode_function_generators.py` `linear_sys_solver='sympy:LU'`.
4. **질량행렬 형태 판별** — `_deduce_system_type`.

## 검증·측정
- `bin/benchmark_pydy_code_gen.py`: 유도/생성/우변/적분 시간 분리 측정(좋은 측정 습관).

## 반면교사
- C 연속성 불일치 시 매 호출 복사.

## 출처
- https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py
- https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/matrix_generator.py
- https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/bin/benchmark_pydy_code_gen.py
