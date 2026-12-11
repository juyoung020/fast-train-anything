# IPOPT adaptive mu + fast_step_computation, 선택적 CasADi jit·expand (`ipopt-options-tuning`)

- 분류: `algo-selection`
- 병목: `iteration-count`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- 근거: [aerosandbox/optimization/opti.py · Opti.solve (ipopt.mu_strategy=adaptive, ipopt.fast_step_computation=yes, jit, expand, detect_simple_bounds)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- 학습에 쓰는 법: 큰 희소 NLP(궤적 최적화)에서 기본 옵션 대신 adaptive mu 와 expand(SX 로 펼침)로 풀이 시간을 줄인다.
- 함정: jit·expand·detect_simple_bounds 는 코드에 "TODO document" — 검증 부족

