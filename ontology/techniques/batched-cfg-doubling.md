# 분류기 없는 안내(CFG)의 조건·무조건 두 번 평가를 배치 두 배 한 번으로 (`batched-cfg-doubling`)

- 분류: `vectorization`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/models/diffusion/model.py · ContextTrajectoryDiffusionModel.forward_with_cond_scale](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- 학습에 쓰는 법: 같은 망을 입력만 달리해 두 번 부르는 계산(가치 두 개, 자기·상대 관측)은 배치 축으로 붙여 한 번에 평가한다.
- 함정: cond_scale==1 이면 무조건 경로를 아예 건너뜀

```
uncond_context = context.null()
context_total = context.concat_batch(uncond_context)
x_total = torch.cat((x, x), dim=0)
pred_total = self.network(x_total, time_total, context_total)
```

