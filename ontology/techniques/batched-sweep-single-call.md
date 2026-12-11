# 격자 전체 조건을 한 배열로 쌓아 해석 한 번에 평가 (`batched-sweep-single-call`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py · train_model](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py), [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/compute_wing_induced_velocity.py · compute_wing_induced_velocity](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/compute_wing_induced_velocity.py)
- 학습에 쓰는 법: 파이썬 루프 대신 조건 축을 첫 차원으로 쌓아 NumPy 브로드캐스팅 한 번으로 표를 만든다
- 함정: (n_mach, 패널, 패널) 3차원 배열이라 패널 수 제곱 x 조건 수 메모리

```
conditions.freestream.mach_number    = Machs
conditions.aerodynamics.angles.alpha = np.ones_like(Machs)*AoAs
# induced velocity: U = np.zeros((n_mach, shape[1], shape[2]), dtype=np.float32)
```

