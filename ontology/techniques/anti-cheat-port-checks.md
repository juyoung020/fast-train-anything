# 기록값 하드코딩·원본 실행·다른 프로그램 실행·기록 파일 읽기·테스트/assert 감소·unwrap/panic·과대 줄 수를 gate 에서 거부 (`anti-cheat-port-checks`)

- 분류: `verification`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/gate.rs · recorded-literal 검사, 테스트 수 비교](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate.rs), [src/stdlib_copies.rs · 손으로 쓴 표준 라이브러리 복제 탐지](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/stdlib_copies.rs)
- 학습에 쓰는 법: 에이전트가 쓴 커널이 기록된 보상값 표를 박거나 원본 파이썬을 몰래 부르지 않는지 정적으로 막는다
- 함정: 예외는 '// recorded-literal: <이유>', '// INFALLIBLE: <이유>' 주석으로만, 개수가 판정문에 드러남

