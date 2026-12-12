# Tracy 프로파일링 구역을 선택적으로 켜 오버헤드 없이 핫스팟 확인 (`tracy-optional-profiling-zones`)

- 분류: `diagnose`
- 병목: `measurement-error`
- 사용 저장소: 1개

다른 이름: Tracy 프로파일러 존을 데코레이터로, 미설치 시 no-op

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/reaf/simulation/torch/_src/core/profile.py · profile.trace / profile.scope](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/profile.py)
- 학습에 쓰는 법: 학습 루프 단계에 항상 켜 둘 수 있는 무비용 프로파일 존을 박아 둔다.

