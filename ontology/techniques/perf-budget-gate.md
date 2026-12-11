# gate-settings.json 의 함수별 max_times_original·max_ms 예산을 같은 이식 버전의 마지막 bench 결과로 gate 에서 검사 (`perf-budget-gate`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/gate_settings.rs · budgets_check / evaluate_budgets](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate_settings.rs)
- 학습에 쓰는 법: 학습 스텝 처리량(SPS) 하한을 예산으로 두고 회귀 시 통과 불가로 만든다
- 함정: gate 는 bench 를 직접 돌리지 않음 — bench 후 gate
- 함정: 예산 상향은 사용자만

