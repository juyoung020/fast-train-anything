# 부동소수는 /e-a/ <= tol*max(/e/,/a/,1) 로만 느슨하게, 1e-6 초과는 명시 허가, 정수·문자열·3 vs 3.0 은 정확히 (`float-relative-tolerance-parity`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개

다른 이름: 부동소수는 |e-a| <= tol*max(|e|,|a|,1) 로만 느슨하게, 1e-6 초과는 명시 허가, 정수·문자열·3 vs 3.0 은 정확히

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/tolerance.rs · near / check_bounded / LARGE](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/tolerance.rs)
- 학습에 쓰는 법: FMA·연산 순서가 다른 GPU 커널 이식에서 '비트 동일' 대신 사용자가 정한 상대 허용오차로 판정하되 그 값을 판정문 첫 줄에 드러낸다
- 함정: 허용오차를 넓혀 불일치를 없애는 것 금지 — 허용오차 밖 차이는 이식 버그
- 함정: tolerance 는 crate 에 저장되어 이후 diff·gate·enable·report 가 모두 같은 값을 쓴다

```
pub const LARGE: f64 = 1e-6;
pub(crate) fn near(e: f64, a: f64, tolerance: f64) -> bool {
    (e - a).abs() <= tolerance * e.abs().max(a.abs()).max(1.0)
}
```

