# 확산 역과정 매 스텝 x0 예측에 제약 에너지 기울기를 적용(분류기 없는 재학습 불필요 조건화) (`gradient-guided-sampling`)

- 분류: `gradient-based`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [kfxw/DiffGeo](../../analyses/kfxw__DiffGeo.md)

- 근거: [src/diffgeo/diffusion.py · sample_loop (guidance_fn, torch.autograd.grad)](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/diffusion.py)
- 학습에 쓰는 법: 목표 조건별로 생성모델을 다시 학습하지 않고 샘플링 시 미분 가능한 제약 손실로 끌어당긴다.
- 함정: 가이던스 스텝마다 모델 순전파+역전파가 한 번 더 들어 샘플링 비용이 약 2배 이상(추정).

```
guided_x = x.detach().requires_grad_(True)
pred_x0 = model(guided_x, t)
energy = guidance_fn(pred_x0)
grad = torch.autograd.grad(energy.sum(), guided_x)[0]
x = (guided_x - guidance_scale * schedule.betas[step] * grad).detach()
```

