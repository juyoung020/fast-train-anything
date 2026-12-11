# selftest — 일부러 틀린 이식 17종(no-op, 항상 예외, 기록값 표, 원본 호출, cases 포함 등)을 심어 diff/gate 가 각각 거부하는지 확인 (`negative-verification`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 2개

다른 이름: --negative 로 실제 버그 수정 하나를 되돌려 검증기가 잡는지 확인 / selftest — 일부러 틀린 이식 17종(no-op, 항상 예외, 기록값 표, 원본 호출, cases 포함 등)을 심어 diff/gate 가 각각 거부하는지 확인

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/selftest.rs · PLANTS](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/selftest.rs)
- 학습에 쓰는 법: tfa 의 parity/gate 검사기 자체를 일부러 틀린 커널(상수 반환, 기록값 표, NaN 무시)로 검증한다
- 함정: '잡혔다'는 그 버그를 막도록 설계된 검사가 거부했을 때만 인정

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fdm_verify.py · --negative](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fdm_verify.py)
- 효과: claim: 수직 원심 항(0.2 % g) 제거 시 ẇ 가 임계의 100배 오차로 실패; source: docs/verification.md; conditions: torch·커널 모두
- 학습에 쓰는 법: 대조 검증기를 만들면 알려진 버그를 되살려 검출되는지 먼저 확인한다.

