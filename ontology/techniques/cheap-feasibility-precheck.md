# 비싼 해석 전에 기하 제약 검사로 무효 설계 배제, 속도 줄여 재시도 (`cheap-feasibility-precheck`)

- 분류: `lazy-auxiliary-compute`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/particle_swarm.f90 · eval_design_is_valid, max_retries=3, speed_reduction *= 0.8](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90)
- 학습에 쓰는 법: 탐색 후보가 물리적으로 불가능한지 싼 검사로 먼저 거르고, 실패하면 섭동 크기를 줄여 다시 뽑는다.
- 함정: 재시도 상한 후에도 무효면 그대로 진행(벌점 목적값)

