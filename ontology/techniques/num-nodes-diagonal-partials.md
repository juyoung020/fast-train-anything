# ODE 컴포넌트를 num_nodes 축으로 벡터화하고 부분미분을 rows=cols=arange(nn) 대각 희소로 선언 (`num-nodes-diagonal-partials`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [OpenMDAO/Aviary](../../analyses/OpenMDAO__Aviary.md)

- 근거: [aviary/mission/energy_state/ode/range_rate.py · RangeRate.setup_partials (declare_partials rows=arange, cols=arange)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/mission/energy_state/ode/range_rate.py), [aviary/mission/energy_state/ode/energy_state_ODE.py · EnergyStateODE (num_nodes)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/mission/energy_state/ode/energy_state_ODE.py)
- 학습에 쓰는 법: 궤적 최적화로 교사 궤적을 만들 때 노드 독립 연산은 대각 희소 미분으로 선언
- 함정: 대각 선언을 빼먹으면 OpenMDAO 가 밀집 야코비안을 할당(노드 수 제곱)

```
arange = np.arange(self.options['num_nodes'])
self.declare_partials(..., rows=arange, cols=arange)
```

