# GPU atomicAdd 순서 차이는 ~1e-15 로 허용, 비트 일치는 별도 빌드 옵션 (`atomic-order-nondeterminism-budget`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [CHANGELOG.md · RADARSIMX_DEVICE_PARITY build option](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- 효과: claim: 비트 일치 빌드는 약 1.7배 느림; source: CHANGELOG.md; conditions: 기본 꺼짐
- 학습에 쓰는 법: 결정성 검사용 느린 빌드 플래그와 빠른 기본 빌드를 분리

