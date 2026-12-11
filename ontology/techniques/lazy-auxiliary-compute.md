# 필요 없으면 이상점(ideal point) 계산을 끈다 (`lazy-auxiliary-compute`)

- 분류: `kernel-structure`
- 병목: `algorithmic-complexity`, `launch-overhead`, `memory-roundtrip`, `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 8개

다른 이름: 2차 항 식별은 필요할 때만(기본은 비선형으로 취급), 선형 합은 quicksum(linear=True) 로 압축 표현 / 고장 주입 단계는 첫 고장 때만 해당 세그먼트 재캡처 / 비전 캡처를 별도 주기(IMG_CAPTURE_FREQ)로만, 지면효과·항력·다운워시는 선택 모드 / 선별 단계에서는 기울기 계산 생략(with_grad=False) / 전처리 대각 벡터를 2차 분기 안에서만 할당(1차 경로는 비용 0) / 충돌 정보가 있을 때만 충돌 응답 계산 / 카메라 렌더·RTF 표시는 해당 주기·렌더 모드일 때만 / 필요 없으면 이상점(ideal point) 계산을 끈다

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · preconditioner_diagonal (if constexpr)](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 효과: claim: 작은 문제에서 ~5% 절약; source: include/cppoptlib/solver/lbfgs.h; conditions: 1차 문제
- 학습에 쓰는 법: 옵션 기능의 버퍼는 그 기능이 켜졌을 때만 만든다.

```
// For first-order problems ... allocating
// a fresh dynamic-sized vector every outer iteration costs ~5 percent
// of total run time at small problem sizes.  We hoist the allocation
// into the second-order branch
```

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- 근거: [doc/OnlineDocs/explanation/philosophy/expressions/performance.rst · quicksum / lazy identification of quadratic terms](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/doc/OnlineDocs/explanation/philosophy/expressions/performance.rst)
- 학습에 쓰는 법: 구조 분석을 필요할 때로 미루고, 구조를 아는 경우 호출자가 힌트를 줌
- 함정: quicksum 이 내장 sum 보다 느릴 수 있으나 이후 표준형 생성이 빨라짐(문서)

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [ARCHITECTURE.md · sim.inject(path, mode) — The stage joins the graph at the signal's first fault](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/ARCHITECTURE.md)
- 학습에 쓰는 법: 드물게 쓰는 부가 계산은 기본 그래프에서 빼서 평상시 비용 0

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- 근거: [physics/src/fast_physics.cpp · FastPhysicsModel::StepPhysicsBody (Step 3 - with collision response if needed)](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/src/fast_physics.cpp)
- 학습에 쓰는 법: 접촉 없는 스텝은 충돌 경로를 건너뛴다

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- 근거: [PyFlyt/core/drones/quadx.py · QuadX.update_last (use_camera and physics_step % physics_camera_ratio == 0)](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/drones/quadx.py), [PyFlyt/core/aviary.py · Aviary.step (if self.render; "print RTF every 0.5 seconds, this actually adds considerable overhead")](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/aviary.py)
- 학습에 쓰는 법: 학습 중에는 렌더·디버그 출력 경로를 완전히 끄고, 관측에 필요한 센서만 그 주기로 계산

```
if self.use_camera and (physics_step % self.physics_camera_ratio == 0):
```

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [src/MultiObjectiveAlgorithms.jl · ComputeIdealPoint](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl)
- 효과: claim: 목적 차원 수만큼의 단일목적 풀이 절약; source: README.md; conditions: 이상점 불필요할 때
- 학습에 쓰는 법: 보고용 부가 지표는 기본값 끄기 옵션을 둔다.

```
Computing the ideal point requires as many solves as the dimension of the
objective function. Thus, if you do not need the ideal point information, you
can improve the performance of MOA by setting the `MOA.ComputeIdealPoint()`
```

### [learnsyslab/gym-pybullet-drones](../../analyses/learnsyslab__gym-pybullet-drones.md)

- 근거: [gym_pybullet_drones/envs/BaseAviary.py · BaseAviary.__init__ (VISION_ATTR, IMG_CAPTURE_FREQ) / Physics enum](https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/envs/BaseAviary.py)
- 학습에 쓰는 법: 비싼 렌더링·부가 물리는 필요한 주기·모드에서만 켠다.
- 함정: IMG_CAPTURE_FREQ 가 PYB_STEPS_PER_CTRL 배수가 아니면 오류

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · batch_obj_grad(with_grad)](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: 평가 전용 롤아웃에서는 autograd 그래프·기울기 계산을 끈다(no_grad).

```
with_grad: Whether to compute the theta-gradient. ``False`` skips the gradient
    work entirely (the dominant cost: forming ``Rinv``, the per-theta kernel
    derivatives, and the trace terms)
```

