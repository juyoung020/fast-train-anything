# 병렬 결과를 모델 순서로 조립하고 추적 로그도 캡처했다가 순서대로 재생해 직렬 결과와 비트 동일 (`deterministic-ordered-merge`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- 근거: [src/mesh/pool.ts · 모듈 주석 ("so it is the serial result exactly") / run (capture 배열로 trace 재생)](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- 학습에 쓰는 법: 병렬화 전후 결과를 비트 단위로 비교할 수 있게 조립 순서를 고정한다.

