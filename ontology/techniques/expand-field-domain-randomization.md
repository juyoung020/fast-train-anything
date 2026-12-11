# mjb_expand 로 필요한 모델 필드만 시뮬별 배열로 확장(나머지 공유), mjb_setConst 로 파생 상수 갱신 (`expand-field-domain-randomization`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [doc/programming/simulation.rst · Per-simulation models](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- 학습에 쓰는 법: 도메인 랜덤화는 바뀌는 필드만 환경별 배열로.
- 함정: 확장 필드를 바꿔도 파생값은 자동 갱신 안 됨

