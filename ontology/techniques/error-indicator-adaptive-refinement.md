# 유동 지표 × 셀 길이(V^(1/3))로 세분화 대상 선택 — 계산 자원을 필요한 곳에만 (`error-indicator-adaptive-refinement`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [airshaper/adaptive-mesh-refinement](../../analyses/airshaper__adaptive-mesh-refinement.md)

- 근거: [primal_refinement/system/preProcess · createRefVal](https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/system/preProcess), [primal_refinement/constant/dynamicMeshDict · lowerRefineLevel](https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/constant/dynamicMeshDict)
- 학습에 쓰는 법: 학습용 CFD/시뮬 데이터 생성 시 균일 고해상도 대신 지표 기반 국소 세분화로 셀 수를 줄인다. RL 상태 격자·배치점 선택에도 '지표×크기' 정규화 아이디어 적용.
- 함정: 하한값(lowerRefineLevel)을 손으로 정해야 함(curlU 1, gradp 10)
- 함정: maxCells 1e7, maxRefinement 7 상한을 snappyHexMesh 단계와 맞춰야 함

```
// multiply the refinement value with the third root of the cell volume
// This is to discourage the algorithm to keep refining cells that are already small
refVal[celli] = pow(v[celli], 1.0/3.0) * magCurlU[celli];
```

