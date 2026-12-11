# 병렬 영역에서 입자별 결정론적 난수 생성기(기본 시드 파생) (`deterministic-per-particle-rng`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/particle_swarm.f90 · base_seed, next_random_seed](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90)
- 학습에 쓰는 법: 병렬 롤아웃의 난수는 작업자 순서와 무관하게 개체 id 로 파생해 재현성을 확보한다.

