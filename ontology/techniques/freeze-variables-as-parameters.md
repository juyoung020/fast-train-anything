# 변수 범주 동결을 파라미터로 — 재구성 없이 값만 교체 (`freeze-variables-as-parameters`)

- 분류: `warm-start-continuation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- 근거: [aerosandbox/optimization/opti.py · Opti(variable_categories_to_freeze, cache_filename, freeze_style="parameter")](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- 학습에 쓰는 법: 하위 시스템을 고정하고 나머지만 최적화할 때 그래프를 다시 만들지 않고 파라미터 값만 바꾼다.
- 함정: freeze_style="float" 은 상수로 박혀 캐시 로드와 호환 안 됨

