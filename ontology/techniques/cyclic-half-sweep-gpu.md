# GPU 에서 대칭 절반 쌍을 순환 오프셋으로 스레드 균등 분배 + 공유메모리 교환 (`cyclic-half-sweep-gpu`)

- 분류: `kernel-structure`
- 병목: `branch-divergence`, `compute-bound`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem_p4est/dg_3d_gpu.jl · flux_differencing_KAkernel!(…, ::HalfSweep, …)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d_gpu.jl)
- 학습에 쓰는 법: 개체 내부 쌍 계산을 워프/블록에 나눌 때 i<j 삼각 루프 대신 순환 오프셋으로 모든 스레드 반복 수 동일화
- 함정: 노드 수가 짝수면 대척 쌍을 두 스레드가 공유 → 1/2 가중
- 함정: 공유메모리 48 KiB(NVIDIA)/64 KiB(AMD), 워크그룹 1024 초과 시 경고 후 FullSweepGlobal 권장(check_flux_differencing_shared_memory)

```
KernelAbstractions.Extras.@unroll for offset in 1:half_nnodes
    weight = (even_nodes && offset == half_nnodes) ? 0.5f0 : 1.0f0
    ii = mod(i - 1 + offset, NNODES) + 1
    ...
    flux_local[v, i, j, k] = fluxtilde1[v]
    @synchronize
    iib = mod(i - 1 - offset, NNODES) + 1
    du_local = du_local + (weight*derivative_split[i, ii])*fluxtilde1 +
               (weight*derivative_split[i, iib]) * get_node_vars(flux_local, …, iib, j, k)
```

