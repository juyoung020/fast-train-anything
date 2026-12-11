# 필요한 J[i,j] 만 계산하고 (출력,입력) 쌍별로 재사용 (`lazy-cached-jacobian`)

- 분류: `differentiation`
- 병목: `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/gradients/jacobian.py · Jacobian / Jacobians.__call__](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/gradients/jacobian.py)
- 학습에 쓰는 법: PDE 잔차·물리 손실에서 같은 1계 도함수를 여러 항이 쓸 때 한 번만 계산해 역전파 그래프를 줄인다.
- 함정: PyTorch 는 반복마다 캐시(self.Js)를 비워야 메모리 누수가 없다(코드 주석)

```
It is lazy evaluation, i.e., it only computes J[i, j] when needed.
For the (output, input) pair that has been computed before, it will reuse the previous instance
```

