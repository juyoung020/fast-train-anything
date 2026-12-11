# 관측·보상·종료 판정을 커널 하나로 융합(텐서 연산 수십 개 대체) (`fused-obs-reward-reset`)

- 분류: `kernel-fusion`
- 병목: `branch-divergence`, `launch-overhead`, `memory-roundtrip`, `python-overhead`
- 사용 저장소: 3개

다른 이름: Isaac Gym 과제는 보상·비용·리셋을 torch.jit.script 함수와 torch.where 로 전 환경 일괄 계산 / du 0 초기화 커널을 없애고 볼륨 커널이 직접 쓰기(set) / 관측·보상·종료 판정을 커널 하나로 융합(텐서 연산 수십 개 대체)

## 사례

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- 근거: [safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py · compute_hand_reward (@torch.jit.script) / compute_cost](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py), [safety_gymnasium/tasks/safe_isaac_gym/utils/torch_jit_utils.py · compute_heading_and_up / compute_rot (@torch.jit.script)](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/utils/torch_jit_utils.py)
- 학습에 쓰는 법: 제약 RL 비용 신호도 보상과 같은 GPU 텐서 경로·마스크로 계산
- 함정: reset_buf.nonzero() 는 호스트 동기화(동적 크기)

```
self.cost_buf = torch.where(actions[:, 4] < -0.5, torch.ones_like(self.cost_buf), self.cost_buf)
env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/gen/obs_kernel.cu · obs_reward kernel](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/gen/obs_kernel.cu), [cuda_fdm/tests/obs_reward_val.py · CPU 대조 1e-13](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/obs_reward_val.py)
- 효과: claim: RL step 3.68 ms vs ~50 ms (13.6x); source: cuda_fdm/gen/obs_kernel.cu; conditions: 4096 env
- 학습에 쓰는 법: 시뮬보다 관측·보상 계산이 더 오래 걸리는 경우가 많다 — 함께 커널로 융합.
- 함정: CPU 참조 구현과 1e-13 대조를 테스트로 유지

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dg_gpu.jl · calc_volume_integral!(backend::Backend, …) 주석](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg_gpu.jl), [src/solvers/dgsem_p4est/dg_3d_gpu.jl · set_node_vars! instead of add_to_node_vars!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d_gpu.jl)
- 학습에 쓰는 법: 버퍼를 0으로 지우고 누적하는 대신 첫 기록 커널이 덮어쓰게 해 커널 1개·메모리 왕복 1회 절약

```
# we can significantly improve the performance on GPUs by avoiding
# launching an additional kernel for this memory reset. Thus, specialized
# GPU volume kernels write directly into the existing `du` array
```

