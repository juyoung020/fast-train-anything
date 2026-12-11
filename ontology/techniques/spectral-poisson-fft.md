# 주기/디리클레/노이만 경계에 FFT·DCT·DST로 포아송 직접 풀이 (`spectral-poisson-fft`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [pressure_solvers/FFT.py · poisson_fft_dirichlet_neumann](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/FFT.py)
- 학습에 쓰는 법: 단순 경계 영역은 반복 솔버 대신 O(N log N) 스펙트럴 풀이.
- 함정: 장애물(마스크) 있는 영역에서는 정확하지 않음(Brinkman과 조합)

