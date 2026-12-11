# ZCS — 좌표마다 미분하지 않고 스칼라 이동 z 하나에 대해 미분해 DeepONet 도함수 비용 절감 (`zero-coordinate-shift-ad`)

- 분류: `differentiation`
- 병목: `activation-memory`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/zcs/gradient.py · LazyGrad](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/zcs/gradient.py), [deepxde/zcs/__init__.py · Reference: https://arxiv.org/abs/2311.00860](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/zcs/__init__.py)
- 학습에 쓰는 법: 함수 배치×좌표 배치 카테시안 곱 구조(연산자 학습)에서 좌표별 그래프 대신 더미 변수 a·z 로 고계 도함수를 얻어 메모리·시간을 줄인다.
- 함정: TF2/PyTorch/Paddle 만 지원, JAX 미지원(NotImplementedError)

```
omega = (u * self.a).sum()
# cached lower-order derivatives of omega
self.cached_omega_grads = {(0,) * self.n_dims: omega}
```

