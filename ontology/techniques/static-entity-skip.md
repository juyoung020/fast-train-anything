# 정적 모델·하위 링크 집합을 유지해 갱신 제외 (`static-entity-skip`)

- 분류: `divergence`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/systems/physics/Physics.cc · staticEntities (std::unordered_set<Entity>)](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc)
- 학습에 쓰는 법: 움직이지 않는 장애물·지형은 스텝 갱신 경로에서 빼기

