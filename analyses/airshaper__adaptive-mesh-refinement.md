# airshaper/adaptive-mesh-refinement 분석

## 개요
OpenFOAM v2012 motorBike 사례. snappyHexMesh를 castellated(배플)·snap 두 단계로 나눠, 1차 CFD 결과를 castellated 메시에 매핑하고 `refVal` 지표로 `dynamicRefineFvMesh` 세분화 후 다시 스냅. relevance: partial(코드는 설정·셸 스크립트).

## 속도 주장
| 주장 | 출처 |
|---|---|
| 정성적("greatly reduce the computational cost"), 수치 없음 | README.md |

## 기법
- **지표 × 셀 길이 (error-indicator-adaptive-refinement)**: `preProcess` coded functionObject에서 `refVal = V^(1/3) · |curl U|` (또는 `|grad p|`). 작은 셀의 무한 세분화 억제. `dynamicMeshDict`: lowerRefineLevel 1, maxRefinement 7, maxCells 1e7, nBufferLayers 2.
- **거친 풀이 → 매핑 → 세분화 → 재스냅 (coarse-solve-then-refine-restart)**: `Allrun`의 `mapFieldsPar`, polyMesh 파일 복사·경로 sed 치환.
- 학습에 쓰는 법: 데이터 생성 시뮬의 셀 예산을 지표 기반으로 배치.

## 검증
- checkMesh(nonOrthoAngle) 외 없음.

## 출처
- https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/system/preProcess
- https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_refinement/constant/dynamicMeshDict
- https://github.com/airshaper/adaptive-mesh-refinement/blob/f24babf10b4c98b90fae14b8c6e340b7ca48fa84/primal_run/Allrun
