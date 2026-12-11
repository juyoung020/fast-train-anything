# 기록 시점 원본 소스 해시(sha256)를 state.json 에 두고 바뀌면 stale 경고·enable/check 실패 (`source-fingerprint-staleness`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/state.rs · Ctx::stale](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/state.rs), [src/sha256.rs · sha256](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/sha256.rs)
- 학습에 쓰는 법: 원본 환경 코드가 바뀌면 이전 기록·커널 검증을 무효로 표시한다

