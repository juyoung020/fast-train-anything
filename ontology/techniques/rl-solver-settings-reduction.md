# RL 용 MJX 설정 축소 — 솔버 반복 최소(Newton 은 흔히 1회) (`rl-solver-settings-reduction`)

- 분류: `integrator-solver`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개

다른 이름: RL 용 MJX 설정 축소 — 솔버 반복 최소(Newton 은 흔히 1회), contact pair 명시, maxhullvert≤64, eulerdamp 끄기, XLA triton GEMM 플래그

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [doc/mjx.rst · performance tuning / GPU performance](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/mjx.rst)
- 효과: claim: triton GEMM 최대 30%, TPU sparse+Newton 2~3배, GPU dense 10~20%; source: doc/mjx.rst; conditions: MJX-JAX
- 학습에 쓰는 법: RL 시뮬은 솔버 반복을 안정 한계까지 줄이고 필요한 접촉 쌍만.
- 함정: 결과 변경형 — 안정 한계까지만

```
The NEWTON Solver delivers excellent convergence with very few (often just one) solver iterations
XLA_FLAGS=--xla_gpu_triton_gemm_any=true ... This can yield a 30% speedup on NVIDIA GPUs.
```

