# 순방향 dt·분기 기록, 역방향 고정 scan (`record-replay-adjoint`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: 적응 스텝 dt 기록 후 고정 길이 scan 재생으로 역전파

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/solvers/tsit5_replay.py · record_tsit5_jax, make_tsit5_frozen_mesh_closure](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/solvers/tsit5_replay.py), [gradsolve/warp/fused_backward.py · fused backward](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/warp/fused_backward.py)
- 학습에 쓰는 법: 미분 가능 시뮬로 정책을 학습할 때 적응 적분 루프를 미분하지 말고 전방 스텝 열을 기록해 고정 scan 으로 역전파한다.
- 함정: 기울기는 기록한 파라미터 근처에서만 유효(valid near params0)
- 함정: 가장 긴 궤적에 맞춰 패딩
- 함정: dim 64 에서는 재생이 메모리에 안 들어감(dispatch.py 주석)

