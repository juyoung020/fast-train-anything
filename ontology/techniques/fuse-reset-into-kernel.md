# du 0 초기화 커널을 없애고 볼륨 커널이 직접 쓰기(set) (`fuse-reset-into-kernel`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dg_gpu.jl · calc_volume_integral!(backend::Backend, …) 주석](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg_gpu.jl), [src/solvers/dgsem_p4est/dg_3d_gpu.jl · set_node_vars! instead of add_to_node_vars!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d_gpu.jl)
- 학습에 쓰는 법: 버퍼를 0으로 지우고 누적하는 대신 첫 기록 커널이 덮어쓰게 해 커널 1개·메모리 왕복 1회 절약

```
# we can significantly improve the performance on GPUs by avoiding
# launching an additional kernel for this memory reset. Thus, specialized
# GPU volume kernels write directly into the existing `du` array
```

