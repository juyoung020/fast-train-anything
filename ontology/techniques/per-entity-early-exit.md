# 속도가 연속 10스텝 임계 이하인 링크는 hibernation(계산 생략) (`per-entity-early-exit`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`, `launch-overhead`, `low-occupancy`, `tail-latency`
- 사용 저장소: 3개

다른 이름: 끝난 드론은 인덱스 부분집합에서 빼고 남은 드론만 적분 / 남은 world 가 메가커널 상주 용량 이하가 되면 world 당 블록 1개 메가커널로 넘겨 반복 루프를 커널 안에서 — "가장 느린 world 를 기다리지 않음" / 속도가 연속 10스텝 임계 이하인 링크는 hibernation(계산 생략)

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/rigid_solver.py · _use_hibernation](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/rigid_solver.py)
- 학습에 쓰는 법: 물체가 많이 쉬는 조작 장면에서 정지 물체 연산 생략
- 함정: 미분 모드에선 꺼짐(반복 기록이 모든 링크를 요구)

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · _megakernel_round / _megakernel_capacity / _solve_megakernel](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: 수렴 반복 수가 world 마다 다른 배치 솔버의 꼬리 지연 제거
- 함정: sleep·결정 모드·DISCRETE 적분·희소 elliptic 에선 메가커널 미지원(_megakernel_supported)

```
MEGAKERNEL_THREADS_PER_SM = 512   # 16 blocks x 32 → 128 regs/thread; 무제한이면 255 regs, 블록 절반
return block_size * min_grid_size // _megakernel_block_dim(m, d)   # 상주 가능 world 수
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

