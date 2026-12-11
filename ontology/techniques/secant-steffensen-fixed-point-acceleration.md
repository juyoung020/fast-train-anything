# MultiApp 피카르 고정점 반복을 이전 두 반복값으로 Secant/Steffensen 가속 후 이완 (`secant-steffensen-fixed-point-acceleration`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [idaholab/moose](../../analyses/idaholab__moose.md)

- 근거: [framework/src/executioners/SecantSolve.C · SecantSolve](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/executioners/SecantSolve.C), [framework/src/executioners/SteffensenSolve.C · SteffensenSolve](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/executioners/SteffensenSolve.C)
- 학습에 쓰는 법: 결합된 두 시뮬(예 공력-구조) 사이 고정점 반복 수를 줄인다. anderson-acceleration 의 가벼운 대안.
- 함정: Steffensen 은 짝수·홀수 반복을 번갈아 써야 함 — 반복 수 의미가 바뀜

