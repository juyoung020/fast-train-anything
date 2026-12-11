# 평가 시간이 들쭉날쭉한 개체 평가를 OpenMP SCHEDULE(DYNAMIC)으로 (`dynamic-schedule-parallel-eval`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

