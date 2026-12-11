# 모터 ODE 를 파라미터 변경 시 한 번 만든 상수 행렬과 특징 벡터(ω, i, u, ω·i)의 곱 하나로 평가 (`linear-in-features-model-matrix`)

- 분류: `memory-layout`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- 근거: [src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py · PermanentMagnetSynchronousMotor._update_model](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py), [src/gym_electric_motor/physical_systems/electric_motors/synchronous_motor.py · SynchronousMotor.electrical_ode](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/synchronous_motor.py)
- 학습에 쓰는 법: 파라미터 무작위화가 있는 동역학을 상수 행렬로 미리 접어 두면 배치화(행렬 배치 곱)·GPU 포팅이 쉬워짐
- 함정: 특징 벡터를 매 호출 np.array 로 새로 만듦(작은 할당)

```
self._model_constants = np.array([
  #  omega,  i_d,  i_q, u_d, u_q,  omega*i_d,  omega*i_q
  [ 0, -mp['r_s'], 0, 1, 0, 0, mp['l_q'] * mp['p']], ...])
return np.matmul(self._model_constants, np.array([omega, state[I_SD], state[I_SQ], u_dq[0], u_dq[1], omega*state[I_SD], omega*state[I_SQ]]))
```

