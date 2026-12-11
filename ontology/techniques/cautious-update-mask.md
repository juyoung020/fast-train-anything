# 업데이트와 기울기 부호가 다른 성분은 축소(Cautious), weight decay 도 같은 부호일 때만 (`cautious-update-mask`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [lucidrains/lion-pytorch](../../analyses/lucidrains__lion-pytorch.md)

- 근거: [lion_pytorch/cautious_lion.py · CautiousLion.step](https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/cautious_lion.py)
- 학습에 쓰는 법: 모멘텀이 현재 기울기와 반대로 미는 성분을 줄여 진동을 줄인다(어떤 모멘텀 옵티마이저에도 덧붙일 수 있음).

```
align_mask = (update * grad) > 0
scale = torch.where(align_mask, torch.ones_like(grad), cautious_factor)
wd_mask = (update * p > 0).float() if cautious_wd else 1.
```

