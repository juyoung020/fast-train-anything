# CasADi Callback 안에서 Warp GPU 커널로 비용·야코비안을 계산해 CPU NLP 해법(IPOPT)에 연결 (`gpu-kernel-in-solver-callback`)

- 분류: `sim-porting`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- 근거: [src/environment/convolution.py · BaseConvolutionFunctor](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- 학습에 쓰는 법: 비싼 항 하나(충돌·접촉)만 GPU 로 빼고 나머지 최적화 구조는 기존 CPU 해법을 유지하는 점진적 포팅.
- 함정: 콜백마다 호스트↔장치 왕복 — 결정 변수가 작을 때만 유리(추정:)

