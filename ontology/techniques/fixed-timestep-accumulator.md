# 렌더 프레임과 분리된 고정 dt 누적기 루프 (`fixed-timestep-accumulator`)

- 분류: `divergence`
- 병목: `correctness-risk`
- 사용 저장소: 2개

다른 이름: FixedUpdate 고정 타임스텝 누적기 / 렌더 프레임과 분리된 고정 dt 누적기 루프

## 사례

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- 근거: [crates/bevy_time/src/fixed.rs · Time<Fixed>](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_time/src/fixed.rs)
- 학습에 쓰는 법: 렌더 프레임률과 무관한 결정적 물리 스텝으로 학습·재현성을 확보한다.

### [simmeon/aircraft-stability](../../analyses/simmeon__aircraft-stability.md)

- 근거: [main.js · mainLoop](https://github.com/simmeon/aircraft-stability/blob/fcf1f56e2f4c9ed4c52811748483b2e15c51d6e1/main.js)
- 학습에 쓰는 법: 시각화·실시간 뷰어에서 물리 스텝을 프레임률과 분리해 결정적으로 유지한다.
- 함정: 오일러 적분(dt=0.004)이라 감쇠 낮은 모드에서 수치 감쇠/발산 오차

```
while (accumulatedTime >= dt) {
  x = SOLVER.eulerStep(x, de, A, B, dt);
  accumulatedTime -= dt;
}
requestAnimationFrame(mainLoop);
```

