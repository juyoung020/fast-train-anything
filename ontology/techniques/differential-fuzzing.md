# 새 시드로 원본과 이식본을 동시에 돌려 기록이 놓친 불일치를 찾고 --keep 으로 케이스에 추가 (`differential-fuzzing`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/fuzz.rs · fuzz (seed, time, keep, generator, journal)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/fuzz.rs)
- 학습에 쓰는 법: 환경 커널 이식 후 무작위 상태·행동을 시간 제한으로 계속 넣어 원본과 다른 지점을 케이스로 굳힌다
- 함정: 수정 레인과 탐색 레인을 분리: diff 수정 중엔 새 입력을 찾지 않는다

