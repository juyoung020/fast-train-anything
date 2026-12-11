# 평균 가중치를 (k+1)^r · lr_max^p 로 — 워밍업 초기 반복의 평균 기여를 줄임 (`lr-warmup-weighted-averaging`)

- 분류: `convergence-control`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- 근거: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.step (weight_lr_power)](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- 학습에 쓰는 법: 워밍업과 반복 평균을 같이 쓸 때 초기의 나쁜 반복이 최종 평균을 끌어내리지 않게.
- 함정: v1.3 에서 워밍업 중 weight decay 동작 변경 — 옛 동작은 AdamWScheduleFreePaper

