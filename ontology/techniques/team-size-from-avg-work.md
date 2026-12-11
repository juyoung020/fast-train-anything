# 평균 클러스터 크기로 2의 거듭제곱 팀 크기 결정(최소 1워프, 권장 상한) (`team-size-from-avg-work`)

- 분류: `registers-occupancy`
- 병목: `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precice/precice](../../analyses/precice__precice.md)

- 근거: [src/mapping/device/KokkosPUMKernels_Impl.hpp · impl::findTeamSize](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- 학습에 쓰는 법: 개체당 작업 크기가 다양할 때 평균 크기 기반 블록 크기, CPU 백엔드는 런타임 자동

```
// If using OpenMP, Kokkos::AUTO works best
// Ensure minimum of one warp for the GPU to avoid partial-warp inefficiency
int maxRecommended = policy.team_size_recommended(functor, Kokkos::ParallelForTag());
```

