# 스캔 구현 선택: Pallas / associative / 선형 네이티브 (`dual-backend-dispatch`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `developer-time`, `python-overhead`
- 사용 저장소: 2개

다른 이름: numpy/CasADi 이중 백엔드 디스패치로 물리 코드 하나를 수치·기호 양쪽에 / 스캔 구현 선택: Pallas / associative / 선형 네이티브

## 사례

### [google-deepmind/recurrentgemma](../../analyses/google-deepmind__recurrentgemma.md)

- 근거: [recurrentgemma/jax/scan.py · ScanType](https://github.com/google-deepmind/recurrentgemma/blob/2efa84dac0e68e63547a27a18fa943c98f1c312e/recurrentgemma/jax/scan.py)
- 학습에 쓰는 법: 장치별 최적 스캔 선택

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- 근거: [aerosandbox/numpy/determine_type.py · is_casadi_type](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/determine_type.py), [aerosandbox/numpy/arithmetic_monadic.py · sum/mean (if not is_casadi_type(x) → _onp.sum)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/arithmetic_monadic.py)
- 학습에 쓰는 법: 환경 동역학을 numpy·JAX·CasADi 어디서나 돌게 짜면 같은 코드로 롤아웃(수치)과 궤적 최적화(기호 미분)를 공유.
- 함정: 기호 경로에서는 파이썬 분기(if x > 0)가 불가 — np.where 류 사용 강제

