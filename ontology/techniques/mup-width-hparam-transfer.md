# μP — 폭 배수(width_mult)로 행렬 lr 을 1/폭, 출력층 입력을 1/폭, 어텐션 1/d 로 보정해 작은 모델 HPO 결과를 큰 모델에 이식 (`mup-width-hparam-transfer`)

- 분류: `hyperparameter-optimization`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [microsoft/mup](../../analyses/microsoft__mup.md)

- 근거: [mup/optim.py · MuAdam](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/optim.py), [mup/layer.py · MuReadout.forward](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/layer.py), [README.md · attention_scores = query @ key.T * 8 / d](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/README.md)
- 학습에 쓰는 법: 정책망·월드모델 크기를 키울 때 큰 모델로 HPO 를 반복하지 않고 작은 폭에서 찾은 lr·초기화 배수를 그대로 쓴다.
- 함정: set_base_shapes(model, base, delta=delta) 필수 — delta 모델은 바꿀 모든 폭 차원(d_ffn, nhead, dhead 등)을 base 와 다르게 해야 '무한' 차원을 인식
- 함정: Adam 계열은 행렬 lr /= width_mult, SGD 계열은 벡터 lr *= width_mult·행렬 lr /= fan_in/fan_out 비 — 옵티마이저 계열에 따라 규칙이 다름
- 함정: decoupled wd 옵티마이저는 decoupled_wd=True 로 wd 스케일 생략
- 함정: _rescale_parameters 는 멱등이 아님 — 체크포인트에서 불러온 모델에 다시 set_base_shapes 할 때 rescale_params=False
- 함정: 어텐션 1/d (8/d 는 d=64 에서 1/sqrt(d) 와 호환)

```
if p.infshape.ninf() == 2:
    matrix_like_p[p.infshape.width_mult()]['params'].append(p)
for width_mult, group in matrix_like_p.items():
    group['lr'] /= width_mult
    if not decoupled_wd: group['weight_decay'] *= width_mult
# MuReadout: super().forward(self.output_mult * x / self.width_mult())
```

