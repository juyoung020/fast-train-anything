# 업데이트를 부호(sign)로 — 모든 성분 같은 크기, 옵티마이저 상태는 모멘텀 1개 (`sign-momentum-update`)

- 분류: `optimizer-design`
- 병목: `memory-bandwidth`, `optimizer-state-memory`
- 사용 저장소: 1개

## 사례

### [lucidrains/lion-pytorch](../../analyses/lucidrains__lion-pytorch.md)

- 근거: [lion_pytorch/foreach.py · Lion.step](https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/foreach.py)
- 학습에 쓰는 법: Adam 대비 옵티마이저 상태 메모리 절반·업데이트 대역폭 감소. 큰 배치 언어/비전 사전학습에서.
- 함정: README: lr 은 AdamW 의 3~10배 작게, decoupled wd 는 3~10배 크게(유효 감쇠 lr·λ 유지). 스케줄 시작·정점·끝 값을 같은 비율로 바꿔야 함
- 함정: README 경험담: 큰 배치(64 이상)에서만 추천, RL·특이 구조에서는 부정적 결과 보고
- 함정: 불안정하면 β1=0.95, β2=0.98

```
updates = [t.clone() for t in exp_avgs]
torch._foreach_lerp_(updates, grads, 1. - beta1)
torch._foreach_sign_(updates)
torch._foreach_add_(params, updates, alpha = -lr)
torch._foreach_lerp_(exp_avgs, grads, 1. - beta2)
```

