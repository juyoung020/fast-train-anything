# 모델 부분집합 전수 탐색으로 최소 분산 조합 선택 (`model-subset-selection`)

- 분류: `algo-selection`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- 근거: [mxmc/optimizers/model_selection.py · AutoModelSelection.optimize](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/model_selection.py)
- 학습에 쓰는 법: 근사 시뮬이 여러 개면 어떤 조합이 실제로 분산을 줄이는지 비용 포함해 고른다.
- 함정: 모델 수가 늘면 조합 폭발

