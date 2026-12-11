# 헤더 전용 전진 모드 이중수 자동미분 (`forward-mode-dual-ad`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [headeronly/tinyad.hpp · tinyad](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/headeronly/tinyad.hpp)
- 학습에 쓰는 법: 입력 몇 개의 민감도(공탄성 연속법 야코비안)는 이중수로 유한차분 오차 없이.

