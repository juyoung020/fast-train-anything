# 메시 복잡도를 단계별로 고정→점진 전이(2배)하는 연속법 일정 (`complexity-continuation-schedule`)

- 분류: `warm-start-continuation`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- 근거: [pyrefine/controller/smooth_transition.py · ControllerSmoothTransition.compute_complexity](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/smooth_transition.py)
- 학습에 쓰는 법: 시뮬 해상도·난이도 커리큘럼을 계단식이 아닌 고정 구간+점진 전이로 올려 학습 붕괴를 막는다.
- 함정: 한 사이클에 2배로 뛰면 충격파 위치가 움직여 솔버가 불안정 → 4단계 전이로 완화(docstring)

```
self.steps_per_complexity = 5
self.complexity_multiplier = 2.0
self.steps_per_transition = 4
complexity = self.initial_complexity * self.complexity_multiplier**(exponent)
```

