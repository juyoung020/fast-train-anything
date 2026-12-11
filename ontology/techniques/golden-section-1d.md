# 1차원 황금분할 탐색 (`golden-section-1d`)

- 분류: `algo-selection`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/optimization/general/onedim/GoldenSectionSearchOptimizer.java · GoldenSectionSearchOptimizer](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/onedim/GoldenSectionSearchOptimizer.java)
- 학습에 쓰는 법: 변수 하나짜리 설계·튜닝은 다차원 탐색 대신 황금분할로 평가 수를 줄인다.

