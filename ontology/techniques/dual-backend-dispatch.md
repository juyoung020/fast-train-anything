# numpy/CasADi 이중 백엔드 디스패치로 물리 코드 하나를 수치·기호 양쪽에 (`dual-backend-dispatch`)

- 분류: `differentiation`
- 병목: `developer-time`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- 근거: [aerosandbox/numpy/determine_type.py · is_casadi_type](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/determine_type.py), [aerosandbox/numpy/arithmetic_monadic.py · sum/mean (if not is_casadi_type(x) → _onp.sum)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/arithmetic_monadic.py)
- 학습에 쓰는 법: 환경 동역학을 numpy·JAX·CasADi 어디서나 돌게 짜면 같은 코드로 롤아웃(수치)과 궤적 최적화(기호 미분)를 공유.
- 함정: 기호 경로에서는 파이썬 분기(if x > 0)가 불가 — np.where 류 사용 강제

