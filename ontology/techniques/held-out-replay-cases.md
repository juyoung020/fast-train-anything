# 기록 호출의 5번째마다(k%5==4) 에이전트에게 숨기고 verify 때만 재생, 실패 시 값은 '(held out) f(…)' 로 가림 (`held-out-replay-cases`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: gate 가 새 시드의 신선한 입력·기록 입력 1곳 변형·클래스 상태 재탐색으로 이식본이 본 적 없는 케이스를 추가 대조 / 기록 호출의 5번째마다(k%5==4) 에이전트에게 숨기고 verify 때만 재생, 실패 시 값은 '(held out) f(…)' 로 가림

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/backend.rs · held / redact_held_out](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/backend.rs)
- 학습에 쓰는 법: 에이전트가 커널을 기록값에 맞춰 특수 처리하지 못하도록 검증 입력 일부를 보여주지 않는다
- 함정: 기록 5개 미만이면 홀드아웃 0 — 경고 출력(no_holdout_warning)

```
/// Every 5th recorded call is held out.
fn held(k: usize) -> bool {
    k % 5 == 4
}
```

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/gate.rs · held-out 검사 (held_out_cases, held_out_seed)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate.rs)
- 학습에 쓰는 법: 커널 이식 검증에 기록 입력만 쓰지 말고 새 시드의 관측·상태를 따로 뽑아 과적합(기록값 하드코딩) 이식을 걸러낸다
- 함정: TS/JS napi·Python PyO3 만 적용, 다른 언어는 노트와 함께 건너뜀

