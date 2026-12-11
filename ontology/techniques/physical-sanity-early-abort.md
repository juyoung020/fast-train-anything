# 최대 속도가 자유류의 10배를 넘으면 비물리 해로 판정(시작 과도 구간 이후에만) (`physical-sanity-early-abort`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- 근거: [backend/app/runner.py · Runner._speed_not_physical (MAX_SPEED_FACTOR = 10.0, MAX_SPEED_MIN_ITER = 100)](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py)
- 학습에 쓰는 법: 시뮬 롤아웃에서 물리 상한(속도·에너지) 위반을 감시해 발산 에피소드를 일찍 끊고 결과에 섞이지 않게 한다
- 함정: 잔차가 건강해 보여도 깨진 STL의 내부 공동 제트(자유류 900배 측정)가 힘 적분을 오염시킨다 — 잔차만 보면 놓침
- 함정: 프롭 디스크가 있으면 시작 과도가 길어(반복 ~80까지) 판정 시작 시점을 늦춰야 한다

```
start = max(cls.MAX_SPEED_MIN_ITER, cls.AUTOSTOP_MIN_FRAC * iterations)
return (umax is not None and it >= start and umax > cls.MAX_SPEED_FACTOR * u0)
```

