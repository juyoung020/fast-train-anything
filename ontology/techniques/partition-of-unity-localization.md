# 전역 RBF 보간을 겹치는 지역 클러스터로 분할(분할단위) 후 가중 합성 (`partition-of-unity-localization`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precice/precice](../../analyses/precice__precice.md)

- 근거: [src/mapping/PartitionOfUnityMapping.hpp · PartitionOfUnityMapping](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/PartitionOfUnityMapping.hpp), [src/mapping/device/KokkosPUMKernels_Impl.hpp · compute_weights (normalizedWeights)](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- 학습에 쓰는 법: 밀집 전역 커널 행렬(O(N³)) 대신 지역 소문제들로 — 대리모델·보간장 구축 비용 절감
- 함정: 출력 정점이 어느 클러스터에도 안 들면 오류 — 정상성 검사 포함

