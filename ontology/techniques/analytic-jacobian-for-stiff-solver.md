# 모터·부하가 해석적 야코비안을 제공하면 자동으로 암시적(LSODA/Radau/BDF) 솔버에 전달 (`analytic-jacobian-for-stiff-solver`)

- 분류: `differentiation`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- 근거: [src/gym_electric_motor/physical_systems/physical_systems.py · SCMLSystem.__init__ (calc_jacobian, HAS_JACOBIAN)](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/physical_systems.py), [src/gym_electric_motor/physical_systems/solvers.py · ScipySolveIvpSolver.set_system_equation ("Only Radau BDF and LSODA support the jacobian")](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/solvers.py), [src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py · electrical_jacobian](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py)
- 학습에 쓰는 법: 강성(전기 시정수 ≪ 기계 시정수) 시스템에서 유한차분 야코비안 대신 해석식 제공

```
if calc_jacobian is None:
    calc_jacobian = self._electrical_motor.HAS_JACOBIAN and self._mechanical_load.HAS_JACOBIAN
```

