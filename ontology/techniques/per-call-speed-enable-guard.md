# verify 가 호출당 시간을 재고 Rust 가 느리면 enable 거부(--force 만 우회) (`per-call-speed-enable-guard`)

- 분류: `measurement`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/pipeline.rs · slower per call in Rust](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/pipeline.rs)
- 학습에 쓰는 법: 커널 이식이 런치·동기화 비용 때문에 오히려 느려지면 켜지지 않게 한다
- 함정: 가장 바깥 루프를 옮겨 경계를 한 번만 건너게 하는 것이 기본 전략

