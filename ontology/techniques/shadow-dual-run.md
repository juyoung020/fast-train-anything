# 원본과 이식본을 나란히 돌려 원본 결과를 반환하고 불일치만 저널에 기록(MODE=old/shadow/new, 단위별 킬 스위치) (`shadow-dual-run`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

다른 이름: 원본과 이식본을 나란히 돌려 원본 결과를 반환하고 불일치만 저널에 기록(MODE=old|shadow|new, 단위별 킬 스위치)

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/shadow.rs · shadow (sample, until, side_effects)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/shadow.rs)
- 학습에 쓰는 법: 실제 학습 실행 중 일부 스텝만 샘플링해 새 커널을 그림자로 돌리고 오차를 저널로 모은다
- 함정: PHP·C#·PowerShell·Swift 는 shadow 없음
- 함정: C shadow 는 스위치 없이 항상 원본 결과

