# 원본 모듈 끝에 표시 블록을 덧붙여 함수를 교체, disable 은 바이트 단위 원복(BOM 보존), FAST_ANYTHING_DISABLE=1 로 1회 원본 실행 (`reversible-marked-block-swap`)

- 분류: `verification`
- 병목: `developer-time`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: enable 이 원본 파일에 표시 블록 하나를 넣어 함수를 Rust 로 재바인딩, disable 은 바이트 단위로 원복, 감사 로그(audit.jsonl) 기록 / 원본 모듈 끝에 표시 블록을 덧붙여 함수를 교체, disable 은 바이트 단위 원복(BOM 보존), FAST_ANYTHING_DISABLE=1 로 1회 원본 실행

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/python.rs · enable / shim](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python.rs)
- 학습에 쓰는 법: 최적화 경로를 원본 코드 수정 없이 넣고 환경변수 하나로 끈다
- 함정: 원본 함수를 직접 고치지 말 것

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/enable.rs · enable / disable](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/enable.rs), [src/audit.rs · audit.jsonl](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/audit.rs)
- 학습에 쓰는 법: 최적화 경로를 플래그 없이 기본값으로 넣되 한 번의 환경변수로 원래 경로를 돌릴 수 있게 한다
- 함정: gate 미통과·기록 불일치면 거부, --force 는 판정에 표시

