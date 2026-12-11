# 관심 출력(CD·CL 등)이 직전 2단계 대비 상대 1 % 안에 들면 다음 해상도로(최대 단계 수 상한) (`converged-quantity-triggered-refinement`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- 근거: [pyrefine/controller/monitor_quantity.py · ControllerMonitorQuantity._monitored_quantities_are_converged](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/monitor_quantity.py), [pyrefine/controller/monitor_forces.py · ControllerMonitorForcesFUN3D](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/monitor_forces.py)
- 학습에 쓰는 법: 커리큘럼 단계 전환을 고정 스텝이 아니라 목표 지표의 상대 변화 수렴으로 판정(objective-based-convergence와 같은 계열).

```
self.maximum_steps_per_complexity = 20
self.relative_tolerance = 0.01
return np.all(normalized_differences < self.relative_tolerance)
```

