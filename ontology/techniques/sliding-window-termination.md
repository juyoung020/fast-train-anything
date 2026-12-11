# x·f·제약위반 변화량을 기간(period) 동안 관찰하는 견고한 종료 (`sliding-window-termination`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/termination/default.py · DefaultSingleObjectiveTermination / DefaultMultiObjectiveTermination](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/termination/default.py)
- 학습에 쓰는 법: 학습 조기종료도 한 번의 정체가 아니라 기간 창 동안의 변화량으로 판정한다.

```
x = RobustTermination(DesignSpaceTermination(xtol), period=period)
f = RobustTermination(SingleObjectiveSpaceTermination(ftol, only_feas=True), period=period)
return max(p)   # 여러 기준 중 가장 진행된 것
```

