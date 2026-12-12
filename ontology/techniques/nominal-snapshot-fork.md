# 단계형 실행 - 공칭 시나리오를 한 번 돌리며 고장 주입 시각(ctimes)마다 모델 사본을 저장하고 (`nominal-snapshot-fork`)

- 분류: `warm-start-continuation`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 단계형 실행 - 공칭 시나리오를 한 번 돌리며 고장 주입 시각(ctimes)마다 모델 사본을 저장하고, 각 고장 시나리오는 t=0 이 아니라 해당 시각 사본에서 시작

## 사례

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- 근거: [src/fmdtools/sim/propagate.py · MultiEventSimulation.run_nom (ctimes = samp.get_times()) / MultiEventSimulation.gen_inputs (self.mdls[scen.time].copy())](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py), [src/fmdtools/sim/propagate.py · Simulation (SimEvent(copy=True))](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py)
- 학습에 쓰는 법: RL 환경에서 공통 접두 구간(예 - 이륙·초기 기동)을 한 번 돌리고 그 시점 상태를 스냅샷해 여러 분기 에피소드를 거기서 시작 — 같은 접두 반복 시뮬 제거
- 함정: 사본 저장 시각 수 x 모델 크기만큼 메모리 사용 (check_mdl_memory 로 사전 점검)
- 함정: 무작위 상태(Rand)가 있는 모델은 사본 시점 상태가 공칭과 같아야 의미가 같음(추정)
- 함정: 풀 사용 시 사본을 피클로 작업자에 보내므로 직렬화 비용 발생(copy=not bool(self.pool))

```
if with_copy:
    kwar['ctimes'] = self.samp.get_times()
...
return [({**sim_kwar, 'scen': scen, 'mdl': self.mdls[scen.time].copy()},
         call_kwar) for scen in scenlist]
```

