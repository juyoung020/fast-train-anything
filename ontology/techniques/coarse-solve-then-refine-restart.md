# 거친 메시 1차 풀이 → 장(field) 매핑 → 세분화 → 재스냅 후 2차 풀이 (`coarse-solve-then-refine-restart`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [airshaper/adaptive-mesh-refinement](../../analyses/airshaper__adaptive-mesh-refinement.md)

- 근거: [primal_run/Allrun · mapFieldsPar](https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_run/Allrun)
- 학습에 쓰는 법: 저해상도 시뮬로 먼저 학습/탐색하고 관심 영역만 고해상도로 올리는 다중 충실도 흐름.
- 함정: 2차 풀이는 potentialFoam으로 다시 초기화하므로 1차 해를 웜스타트로 쓰지는 않음(스크립트 기준)

```
runParallel $decompDict -s "refinement" mapFieldsPar -sourceTime 'latestTime'           -fields '(p U k nut omega)' ../primal_run
```

