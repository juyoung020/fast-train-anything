# NumPy/PyTorch 이중 백엔드(Backend 프로토콜)로 같은 코드에 autograd 보존 (`dual-backend-autograd`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- 근거: [packages/pyapprox/src/pyapprox/util/backends/protocols.py · Backend](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/backends/protocols.py), [packages/pyapprox/src/pyapprox/util/backends/torch.py · TorchBkd](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/backends/torch.py)
- 학습에 쓰는 법: 대리모델·추정기 코드를 한 벌로 두고 기울기가 필요할 때만 torch 백엔드로 바꿔 미분한다.
- 함정: 백엔드 추상화 호출이 작은 연산에서는 오버헤드(추정)

