# 학습 롤아웃 길이 T 를 선형으로 늘리는 커리큘럼(T → T-max, curriculum-frac 지점에 도달) (`rollout-length-curriculum`)

- 분류: `training-loop`
- 병목: `numerical-drift`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [scripts/train_a.py · horizon curriculum (a.T + (T_max - a.T) * x)](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/train_a.py)
- 효과: claim: 3 s 위치 오차 15.5 m → 3.6 m (잠재 모델, T=1 → T=20); source: README.md; conditions: 범위 밖 기체 200 비행, 3 시드 평균
- 학습에 쓰는 법: 학습된 시뮬·세계모델로 RL 을 할 땐 다단계 롤아웃 손실로 학습해야 모델 누적 오차가 줄어든다.
- 함정: 한 스텝 오차는 T 와 거의 무관 — 롤아웃 학습은 자기 예측 위에서의 안정성을 가르친다

```
x = min(1.0, step / max(1, a.curriculum_frac * steps))
return int(round(a.T + (T_max - a.T) * x))
```

