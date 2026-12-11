# 스레드별 du 복제본에 누적 후 합산(원자 연산 없는 scatter) (`per-thread-duplicate-accumulator`)

- 분류: `cpu-parallel`
- 병목: `correctness-risk`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- 근거: [src/equations/main_equations.jl · parallel_fvm_eqs! / combine_duplicated_du!](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/equations/main_equations.jl), [src/solve.jl · get_multithreading_parameters](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl), [src/equations/triangle_contributions.jl · get_parallel_triangle_contributions!](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/equations/triangle_contributions.jl)
- 학습에 쓰는 법: CPU 병렬 환경에서 여러 요소가 같은 상태에 기여(scatter)하면 스레드별 버퍼 + 마지막 합산으로 경쟁·원자연산을 피한다.
- 함정: 메모리 n×스레드수, 합산 단계가 직렬
- 함정: DiffCache(PreallocationTools)로 감싸야 ForwardDiff Dual 로 Jacobian 계산 시에도 버퍼 재사용 가능

```
duplicated_du = DiffCache(similar(u, length(u), nt))
chunked_solid_triangles = [(range, i) for (i, range) in enumerate(index_chunks(solid_triangles; n = nt))]
Threads.@threads for (triangle_range, chunk_idx) in chunked_solid_triangles
...
for _du in eachcol(duplicated_du); du .+= _du; end
```

