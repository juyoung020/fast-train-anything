# 지역 소형 선형계 수천 개를 팀(블록) 하나당 하나로 배치 풀이 (`batched-small-system-team-per-cluster`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precice/precice](../../analyses/precice__precice.md)

- 근거: [src/mapping/BatchedRBFSolver.hpp · BatchedRBFSolver (클래스 주석)](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/BatchedRBFSolver.hpp), [src/mapping/device/KokkosPUMKernels_Impl.hpp · do_batched_qr — TeamPolicy(nCluster, …), TeamThreadRange](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- 학습에 쓰는 법: 환경마다 작은 선형계(접촉·IK·MPC 소문제)를 블록당 1개로 배치하고 작업공간은 공유메모리
- 함정: 팀 하나가 행렬 전체를 맡는 부하 균형은 최선이 아닐 수 있음(코드 주석), Serial 피벗 QR 미지원

```
// We launch one team per local system
ScratchView work(team.team_scratch(0), 2 * verticesPerCluster);
auto scratchSize = ScratchView::shmem_size(2 * maxClusterSize);
```

