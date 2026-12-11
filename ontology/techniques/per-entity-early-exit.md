# 속도가 연속 10스텝 임계 이하인 링크는 hibernation(계산 생략) (`per-entity-early-exit`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`, `load-imbalance`, `tail-latency`
- 사용 저장소: 3개

다른 이름: world별 수렴 → 남은 world 만 megakernel(블록 1개=world 1개)로, 용량 초과면 phase별 커널 / 끝난 드론은 인덱스 부분집합에서 빼고 남은 드론만 적분 / 속도가 연속 10스텝 임계 이하인 링크는 hibernation(계산 생략)

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/rigid_solver.py · _use_hibernation](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/rigid_solver.py)
- 학습에 쓰는 법: 물체가 많이 쉬는 조작 장면에서 정지 물체 연산 생략
- 함정: 미분 모드에선 꺼짐(반복 기록이 모든 링크를 요구)

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · _megakernel_round / _megakernel_capacity / _solve_megakernel](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: 배치 환경에서 수렴 반복 수가 world 마다 다르면 수렴한 것을 빼고 남은 것만 상주 블록으로 처리해 꼬리 지연을 줄인다.
- 함정: 타원 원뿔·희소 Hessian 재구성은 별도 launch 가 더 빨라 megakernel 미사용(측정 근거 주석)
- 함정: megakernel 은 비결정적 atomics — deterministic 변형 없음

```
def _megakernel_round(m, d, ctx, nsolving, waiting, capacity):
  """One round per phase, and whether the worlds still solving exceed the megakernel's capacity."""
# Where the megakernel does not start, it takes over once this many worlds are left.
```

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- 근거: [rotorpy/simulate.py · simulate_batch](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/simulate.py), [rotorpy/vehicles/multirotor.py · BatchedMultirotor.step](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py)
- 학습에 쓰는 법: 비동기 종료 에피소드 묶음에서 죽은 개체 계산 제외(단, GPU 학습이면 마스크 방식이 더 나음)
- 함정: np.nonzero + 팬시 인덱싱(gather/scatter)이 매 스텝 일어나 GPU에선 호스트 동기화 유발
- 함정: 끝난 드론 기록은 NaN 으로 채움

```
running_idxs = np.nonzero(np.logical_not(done))[0]
state.append(vehicles.step(state[-1], control[-1], t_step, idxs=running_idxs.flatten()))
```

