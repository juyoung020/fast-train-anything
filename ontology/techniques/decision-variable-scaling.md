# 파라미터를 초기값 크기로 나눈 무차원 공간에서 최적화(diff_step·경계도 같은 공간) (`decision-variable-scaling`)

- 분류: `problem-structure`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 4개

다른 이름: 기준값으로 미지수 정규화 / 변수·제약·목적 스케일링으로 조건수 개선 / 초기값 자릿수(10^ceil(log10|x0|))로 미지수 스케일 / 파라미터를 초기값 크기로 나눈 무차원 공간에서 최적화(diff_step·경계도 같은 공간)

## 사례

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- 근거: [src/aeroid/estimation.py · identify (reference = np.maximum(np.abs(theta0), 1e-8); s0 = theta0 / reference)](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py)
- 효과: claim: ×1000 크기 재매개변수화에도 결과 rel 1e-4 일치(스케일 불변 검사); source: README.md; conditions: Validated Accuracy 표
- 학습에 쓰는 법: 시뮬 보정·시스템 식별에서 크기가 수십 배 다른 파라미터를 같은 스케일로 맞춰 최소제곱 수렴을 안정시킨다.
- 함정: 초기값이 0 근처면 reference 가 1e-8 로 떨어져 스케일이 망가질 수 있다

```
reference = np.maximum(np.abs(theta0), 1e-8)
lower, upper = _scaled_bounds(names, bounds, reference)
s0 = np.clip(theta0 / reference, lower, upper)
options = {"method": "trf", "diff_step": 1e-4, "x_scale": 1.0}
```

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Library/Mission/Solver/converge.py · add_mission_variables](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Solver/converge.py)
- 학습에 쓰는 법: 물리 기준값을 모를 때 쓰는 값싼 대체 정규화
- 함정: 초기값이 0 이면 스케일 1, 부호·물리 의미 무시

```
factor = np.ceil(np.log10(abs(initial_values)))
factor[np.isinf(factor)] = 0
scale  = 10 ** (factor)
```

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pyOpt_optimization.py · addVar(scale=...), addConGroup(scale=...), scaleColumns/scaleRows](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py)
- 학습에 쓰는 법: 크기 차이가 큰 물리 파라미터 동시 식별 시 1 근처로 스케일해야 SQP·내부점이 빨리 수렴.

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/axial_turbine/performance_analysis.py · scale_values](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py)
- 학습에 쓰는 법: 속도는 분출속도, 엔트로피는 범위로 나누듯 물리 기준값으로 상태·파라미터를 O(1)로 맞추면 유한차분 스텝과 뉴턴 수렴이 안정된다
- 함정: 기준값이 경계조건마다 바뀌므로 운전점마다 다시 계산해야 함

```
v0 = np.sqrt(2 * (h0_in - h_isentropic))   # spouting velocity
scaled_variables[key] = val / v0 if to_normalized else val * v0
(val - s_min) / s_range
```

