# 수렴 루프를 장치 조건 노드로 (`conditional-graph-nodes`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `host-sync`
- 사용 저장소: 1개

다른 이름: 미수렴 world 수(nsolving)를 장치 배열로 두고 wp.capture_while 로 반복, sleep·wake 는 capture_if

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · wp.capture_while(nsolving, while_body=_solver_iteration, ...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py), [mujoco_warp/_src/forward.py · wp.capture_if(woke, on_true=sleep.update_sleep, ...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py)
- 학습에 쓰는 법: 반복 솔버 수렴 판정을 GPU 안에서 — 호스트 왕복 0
- 함정: CUDA 12.4+ 필요, 조건 그래프 안 커널은 @cache_kernel 로 재생성 방지(크래시 회피)

```
wp.capture_while(nsolving, while_body=_solver_iteration, m=m, d=d, ctx=ctx, nsolving=nsolving)
```

