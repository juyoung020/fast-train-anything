# 평가 시간이 들쭉날쭉한 개체 평가를 OpenMP SCHEDULE(DYNAMIC)으로 (`openmp-dynamic-schedule`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`
- 사용 저장소: 2개

다른 이름: 루프마다 상호작용 목록 길이가 달라 OpenMP schedule(dynamic) + 스레드별 임시 목록 / 평가 시간이 들쭉날쭉한 개체 평가를 OpenMP SCHEDULE(DYNAMIC)으로

## 사례

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- 근거: [src/vsp_aero/Solver/VSP_Solver.C · #pragma omp parallel for ... schedule(dynamic); TempInteractionList_[cpu]](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C)
- 학습에 쓰는 법: 개체마다 작업량이 다른 CPU 병렬 루프는 dynamic 스케줄로 부하 불균형을 줄인다.
- 함정: 역방향(adjoint) 누적은 reduction(+:배열) 사용 — 배열 크기만큼 스레드별 사본 메모리

```
#pragma omp parallel for private(Level,Loop,U,V,W,j,VortexEdge,xyz,q) schedule(dynamic)
```

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/particle_swarm.f90 · particle_swarm (!$omp do SCHEDULE(DYNAMIC))](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90), [docs/run_xoptfoil2/cpu_threads.md · cpu_threads = -1](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/docs/run_xoptfoil2/cpu_threads.md)
- 학습에 쓰는 법: 에피소드 길이가 제각각인 CPU 환경 롤아웃은 정적 분할 대신 동적 작업 큐로 작업자에게 준다.
- 함정: 기본 cpu_threads=-1 로 스레드 하나는 남김

```
! Use OMP DYNAMIC (and not STATIC which is default) so every thread will take a new "i"
! when it finished its task. In summary this is much faster as calculation time differs
! very much depending if a xfoil calculation will be made or not (geo constraints!)
!$omp do SCHEDULE(DYNAMIC)
```

