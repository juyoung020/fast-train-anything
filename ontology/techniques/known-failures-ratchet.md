# known-failures.txt 에 넣은 케이스가 통과하기 시작하면 gate 실패(줄 삭제 요구) — 목록은 줄기만 함 (`known-failures-ratchet`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/known_failures.rs · known-failures 처리](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/known_failures.rs)
- 학습에 쓰는 법: 대형 커널을 함수별로 나눠 착륙시킬 때 남은 불일치 목록을 줄어들기만 하는 래칫으로 관리한다
- 함정: 새 항목 추가는 --accept-known-failures N 으로 사용자 승인 필요

