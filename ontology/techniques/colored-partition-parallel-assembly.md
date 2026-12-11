# 격자 파티션을 색칠해 같은 색 파티션끼리만 Threads.@threads 로 동시 조립(쓰기 경쟁 없음) (`colored-partition-parallel-assembly`)

- 분류: `cpu-parallel`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_assembly.jl · eval_and_assemble (for color in pcolors(...); Threads.@threads for part in pcolor_partitions(...))](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl)
- 학습에 쓰는 법: GPU/CPU 환경에서 원자연산 없이 산포(scatter) 조립 — 충돌 없는 색 그룹별로 병렬 실행.
- 함정: 엣지는 양 끝 DOF를 갱신하므로 노드 루프와 같은 색칠 불변식을 공유할 수 없다(별도 패스). 셀 단위 파티션은 국소 스텐실 전체를 소유하므로 한 색 안에서 함께 처리.

```
for color in pcolors(system.assembly_data)
    Threads.@threads for part in pcolor_partitions(system.assembly_data, color)
        ...
# edges: an edge updates both endpoint DOFs and therefore cannot share
# the node loop's partition-coloring invariant.
```

