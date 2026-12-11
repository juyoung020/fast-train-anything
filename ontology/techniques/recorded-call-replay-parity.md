# 원본을 생성 입력+실제 호출로 돌려 결과·예외·변경된 인자·stdout 을 cases.jsonl 로 기록하고 이식본에 재생해 대조 (`recorded-call-replay-parity`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 실제 워크로드를 다시 돌려 핫 함수의 실제 호출을 최대 500개 기록, 원본이 답한 엣지 케이스(NaN, ±inf, -0.0, 빈 값, 비ASCII, 축소 입력) 추가 후 release 빌드에 재생 / 원본을 생성 입력+실제 호출로 돌려 결과·예외·변경된 인자·stdout 을 cases.jsonl 로 기록하고 이식본에 재생해 대조

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/python/runner.py · edges / derive_edges / same](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python/runner.py), [src/pipeline.rs · verify](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/pipeline.rs)
- 학습에 쓰는 법: 실제 학습 실행 중 환경 step 호출을 샘플링해 두고 새 커널 검증 입력으로 쓴다
- 함정: 기록에 실제 인자·반환값이 들어가므로 민감 데이터면 합성 워크로드로
- 함정: 자기참조 값·고립 서로게이트는 그 호출만 기록에서 제외

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/recording.rs · record / fingerprint](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/recording.rs), [src/mismatch.rs · 불일치 그룹화(가능 원인 라벨)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/mismatch.rs)
- 학습에 쓰는 법: 환경 step·보상 함수를 C++/CUDA 로 옮길 때 원본 파이썬 호출을 기록해 두고 새 구현에 그대로 재생해 동등성을 보인다
- 함정: 기록 편집 금지: recorded-from.json 의 FNV-1a+파일별 sha256 지문으로 원본 변경·케이스 편집을 감지
- 함정: 환경·모듈 상태를 읽거나 콜백을 받는 함수는 '아무것도 안 하는 이식'도 통과하므로 원본에 남긴다

