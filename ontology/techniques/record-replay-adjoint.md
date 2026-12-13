# Record forward dt and branches, fixed scan in backward (`record-replay-adjoint`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Record adaptive step dts, then backpropagate by replaying a fixed-length scan

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/solvers/tsit5_replay.py · record_tsit5_jax, make_tsit5_frozen_mesh_closure](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/solvers/tsit5_replay.py), [gradsolve/warp/fused_backward.py · fused backward](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/warp/fused_backward.py)
- Use in training: When training policies through differentiable sims, record the forward step sequence and backprop through a fixed scan instead of differentiating the adaptive integration loop.
- Pitfalls: Gradients valid only near the recorded parameters (valid near params0)
- Pitfalls: Padded to the longest trajectory
- Pitfalls: At dim 64 replay does not fit in memory (dispatch.py comment)

