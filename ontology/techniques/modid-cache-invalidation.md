# 수정 카운터로 캐시 무효화 (`modid-cache-invalidation`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/aerodynamics/AbstractAerodynamicCalculator.java · checkCache / voidAerodynamicCache](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/AbstractAerodynamicCalculator.java)
- 학습에 쓰는 법: 형상 같은 느린 변화 입력에서 파생된 계수를 수정 ID가 바뀔 때만 다시 계산 — 에피소드마다 바뀌는 도메인 랜덤화 파라미터 캐시에 그대로 쓸 수 있다.

