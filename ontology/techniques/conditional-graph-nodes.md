# 미수렴 world 수(nsolving)를 장치 배열로 두고 wp.capture_while 로 솔버 반복, sleep 은 capture_if (`conditional-graph-nodes`)

- 분류: `launch-sync`
- 병목: `host-sync`, `launch-overhead`
- 사용 저장소: 2개

다른 이름: capture_if/capture_while 로 결과 기반 분기·반복(충돌 스케줄러 등) / 미수렴 world 수(nsolving)를 장치 배열로 두고 wp.capture_while 로 솔버 반복, sleep 은 capture_if

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · wp.capture_while(nsolving, while_body=_solver_iteration, ...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py), [mujoco_warp/_src/forward.py · wp.capture_if(woke, on_true=sleep.update_sleep, ...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py)
- 학습에 쓰는 법: 가변 반복 내부 솔버(접촉·IK)를 graph 안에서 장치 조건으로 반복해 호스트 동기화를 없앤다.
- 함정: CUDA 12.4 이상 드라이버/툴킷 필요(warp_util.check_toolkit_driver)

```
wp.capture_while(nsolving, while_body=_solver_iteration, m=m, d=d, ctx=ctx, nsolving=nsolving)
wp.atomic_sub(nsolving_out, 0, 1)  # 수렴한 world 가 감소
```

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Graph capture limitations](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 에피소드 종료·리셋 같은 조건 분기를 장치 조건 노드로.
- 함정: CUDA 12.4+
- 함정: 캡처 밖에서 쓰면 호스트 동기화

```
To branch or loop on simulation results, use warp.capture_if or warp.capture_while.
... Outside capture, these functions copy the condition to the host, which synchronizes the device.
```

