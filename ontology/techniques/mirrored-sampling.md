# 거울 표본(±z)으로 분산 감소 (`mirrored-sampling`)

- 분류: `gradient-free`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- 근거: [cma/options_parameters.py · CMA_mirrors='popsize < 6', CMA_mirrormethod=2](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/options_parameters.py)
- 학습에 쓰는 법: OpenAI-ES 류 정책 탐색에서 대칭 섭동 쌍을 쓰면 같은 평가 수로 기울기 추정 분산이 준다.

