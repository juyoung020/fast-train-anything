# CasADi 기호 모델에서 연속·이산 동역학, 야코비안, 비용 헤시안을 함수로 생성 (`symbolic-prior-model-casadi`)

- 분류: `codegen`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [learnsyslab/safe-control-gym](../../analyses/learnsyslab__safe-control-gym.md)

- 근거: [safe_control_gym/math_and_models/symbolic_systems.py · SymbolicModel.setup_model / setup_linearization](https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/math_and_models/symbolic_systems.py)
- 학습에 쓰는 법: 환경 동역학의 기호 사본으로 MPC 교사·안전 필터·모델기반 RL 의 기울기를 정확·저렴하게 얻는다.
- 함정: PyBullet 실제 물리와 기호 모델이 다름(모델 오차가 벤치마크 의도의 일부)

```
self.fc_func = cs.Function('fc', [self.x_sym, self.u_sym], [self.x_dot], ['x', 'u'], ['f'])
self.fd_func = cs.integrator('fd', self.integration_algo, {...})
self.dfdx = cs.jacobian(self.x_dot, self.x_sym)
self.l_xx = cs.jacobian(self.l_x, self.x_sym)
```

