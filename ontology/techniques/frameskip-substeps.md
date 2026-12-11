# 에이전트 한 스텝 = 물리 mj_step N 회 후 mj_forward 1회(센서용), N 은 이항분포 표본(기본 결정적 10) (`frameskip-substeps`)

- 분류: `training-loop`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- 근거: [safety_gymnasium/bases/underlying.py · Underlying.simulation_forward / SimulationConf (frameskip_binom_n=10, frameskip_binom_p=1.0)](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/underlying.py)
- 학습에 쓰는 법: 정책 주기와 물리 주기를 분리하고 센서 갱신은 하위 스텝 끝에 한 번만
- 함정: p<1 이면 스텝 길이가 무작위(시간 무작위화) — 결정성 원하면 p=1
- 함정: 하위 스텝 루프가 파이썬 for(mocap.move 포함)

```
for _ in range(self.random_generator.binomial(self.sim_conf.frameskip_binom_n, self.sim_conf.frameskip_binom_p)):
    mujoco.mj_step(self.model, self.data)
mujoco.mj_forward(self.model, self.data)  # Needed to get sensor readings correct!
```

