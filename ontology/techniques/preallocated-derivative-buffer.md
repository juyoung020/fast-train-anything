# 미분 벡터 버퍼를 첫 호출에 만들고 이후 슬라이스에 제자리 기록 (`preallocated-derivative-buffer`)

- 분류: `memory-layout`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- 근거: [src/gym_electric_motor/physical_systems/physical_systems.py · SCMLSystem._system_equation (_system_eq_placeholder)](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/physical_systems.py)
- 학습에 쓰는 법: RHS 함수가 매 호출 새 배열을 만들지 않게(파이썬·CPU 시뮬)
- 함정: 같은 버퍼를 반환하므로 호출자가 보관하면 덮어써짐(scipy 는 즉시 복사)

```
self._system_eq_placeholder[: self._load_deriv_size] = self._mechanical_load.mechanical_ode(...).ravel()
self._system_eq_placeholder[self._load_deriv_size :] = self._electrical_motor.electrical_ode(...).ravel()
```

