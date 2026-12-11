# 응답 전체를 JAX AD 로 미분, 유한차분과 대조 검증 (`ad-response-sensitivity`)

- 분류: `differentiation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- 근거: [feniax/intrinsic/dynamicAD.py · 동적 응답 AD 경로](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dynamicAD.py), [feniax/systems/intrinsicADShard.py · AD + shard 조합](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/intrinsicADShard.py)
- 학습에 쓰는 법: 설계·정책 파라미터에 대한 시뮬 응답 기울기를 AD 로 얻어 기울기 기반 최적화나 미분가능 시뮬 학습에 쓴다.

