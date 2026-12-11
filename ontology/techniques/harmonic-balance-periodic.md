# 주기 정상 응답을 시간 전진 대신 조화균형(푸리에 계수)으로 풀이 (`harmonic-balance-periodic`)

- 분류: `algo-selection`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [lib/libhbvlm.cpp · build_scaled_fourier_series / HB 솔버 (uharmonics = 2*harmonics+1)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/lib/libhbvlm.cpp), [scripts/harmonic_balance.py · harmonic_balance](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/scripts/harmonic_balance.py)
- 학습에 쓰는 법: 주기 하중(플러터·로터) 정상 상태만 필요하면 긴 시간 적분 대신 고조파 몇 개의 연립 방정식으로.
- 함정: 과도 응답은 못 잡고, 고조파 수 부족 시 비선형 응답 왜곡

