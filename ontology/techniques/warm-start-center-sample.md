# 근접 샘플 병렬 평가 시 중심 샘플 해로 나머지 웜스타트, skip 메커니즘으로 공통 계산 재사용 (`warm-start-center-sample`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [doc/programming/simulation.rst · Multi-threading (warm-start, skip)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- 학습에 쓰는 법: 샘플링 MPC·유한차분에서 공통 웜스타트로 반복 수 감소.
- 함정: 유한차분처럼 근접 샘플 차이를 쓸 땐 웜스타트 차이가 결과에 섞이지 않게

