# pydy/pydy

## Overview
A generator of numerical right-hand-side functions from SymPy multibody dynamics. A classic case of the "code generation from a model" family.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | Benchmark scripts only |

## Techniques
1. **C+Cython generation**: `codegen/cython_code.py`, `c_code.py`; lambdify and symjit alternatives.
2. **CSE** — `codegen/matrix_generator.py::_generate_cse`.
3. **Symbolic LU inlining**: `ode_function_generators.py` `linear_sys_solver='sympy:LU'`.
4. **Mass-matrix shape detection**: `_deduce_system_type`.

## Verification and measurement
- `bin/benchmark_pydy_code_gen.py`: separate measurement of derivation, generation, right-hand side and integration time (a good measurement habit).

## Anti-patterns
- Copying on every call when C contiguity does not match.

## Sources
- https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py
- https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/matrix_generator.py
- https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/bin/benchmark_pydy_code_gen.py
