# 루프마다 상호작용 목록 길이가 달라 OpenMP schedule(dynamic) + 스레드별 임시 목록 (`openmp-dynamic-schedule`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- 근거: [src/vsp_aero/Solver/VSP_Solver.C · #pragma omp parallel for ... schedule(dynamic); TempInteractionList_[cpu]](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C)
- 학습에 쓰는 법: 개체마다 작업량이 다른 CPU 병렬 루프는 dynamic 스케줄로 부하 불균형을 줄인다.
- 함정: 역방향(adjoint) 누적은 reduction(+:배열) 사용 — 배열 크기만큼 스레드별 사본 메모리

```
#pragma omp parallel for private(Level,Loop,U,V,W,j,VortexEdge,xyz,q) schedule(dynamic)
```

