# 이중 버퍼 상태를 홀수 하위스텝으로 캡처하면 매 재생이 낡은 버퍼에서 시작 → 마지막에 assign 또는 짝수 강제 (`odd-substep-double-buffer-guard`)

- 분류: `launch-sync`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Odd substep counts](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: graph 캡처한 RL 스텝에서 파이썬 참조 스왑은 녹화되지 않으므로 버퍼 교대 짝수성을 확인.
- 함정: 오류 없이 그럴듯하게 돌지만 시뮬이 진행되지 않음
- 함정: CollisionSubstepScheduler 는 짝수 하위스텝을 요구해 회피

```
if self.sim_substeps % 2 == 1 and i == self.sim_substeps - 1:
    self.state_0.assign(self.state_1)
else:
    self.state_0, self.state_1 = self.state_1, self.state_0
```

