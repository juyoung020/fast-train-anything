# PSO 관성 계수 감소 일정(quick/exhaustive 프로파일) (`inertia-schedule-profiles`)

- 분류: `gradient-free`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/particle_swarm.f90 · convergence_profile (whigh, wlow, convrate)](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90)
- 학습에 쓰는 법: 진화 탐색 HPO 는 탐색→수렴 전환 속도를 프로파일로 노출해 예산에 맞춘다.

