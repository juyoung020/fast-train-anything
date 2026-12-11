# 질량행렬 선형계 M x = F 를 기호 LU 로 풀어 C 코드에 펼침(매 스텝 수치 solve 제거) (`symbolic-lu-inlined`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [pydy/pydy](../../analyses/pydy__pydy.md)

- 근거: [pydy/codegen/ode_function_generators.py · _cythonize_symbolic_lusolve, _CSymbolicLinearSolveGenerator, linear_sys_solver='sympy:LU|CH|CRAMER'](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py)
- 학습에 쓰는 법: 소자유도 로봇에서 질량행렬 역산을 상수 크기 분기 없는 C 식으로 만들어 GPU 스레드당 개체 커널에 그대로 넣기 좋다.
- 함정: cython 생성기만 지원, 자유도가 크면 기호식이 폭증

