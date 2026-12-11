# 학습률 스케줄 대신 보간·가중 평균 반복(Schedule-Free) — 끝나는 스텝을 몰라도 됨 (`schedule-free-averaging`)

- 분류: `optimizer-design`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: contrib schedule_free 래퍼 / 학습률 스케줄 대신 보간·가중 평균 반복(Schedule-Free) — 끝나는 스텝을 몰라도 됨

## 사례

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- 근거: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.step](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- 학습에 쓰는 법: 총 학습 길이를 정하기 어려운 RL·연속 학습에서 스케줄 없이 언제 멈춰도 좋은 x 를 얻고, 스케줄 탐색(HPO 차원)을 하나 없앤다.
- 함정: optimizer.train()/eval() 를 model.train()/eval() 과 같이 호출해야 함 — 평가는 x 에서, 기울기는 y 에서. 체크포인트도 eval 모드로 저장
- 함정: BatchNorm 통계가 y 에서 쌓임 — 평가 전 eval 모드로 훈련 배치 수십 개 forward 해 재계산
- 함정: beta 민감 — 긴 학습은 0.95~0.98. 워밍업 권장. lr 은 SGD 10~50배, AdamW 1~10배

```
weight = ((k+1)**r) * (lr_max**weight_lr_power)
weight_sum = group['weight_sum'] = group['weight_sum'] + weight
ckp1 = weight/weight_sum
torch._foreach_lerp_(y, z, weight=ckp1)
torch._foreach_add_(y, grad_normalized, alpha=lr*(beta1*(1-ckp1)-1))
torch._foreach_sub_(z, grad_normalized, alpha=lr)
```

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/contrib/_schedule_free.py · schedule_free](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_schedule_free.py)
- 학습에 쓰는 법: 학습 길이 미정 RL 에서 decay 스케줄 제거.

