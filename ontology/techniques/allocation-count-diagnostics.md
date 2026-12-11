# 조립 루프를 @allocations 로 감싸 할당 수를 매번 측정·경고(희소 패턴 성장 중·병렬 고정비는 제외) (`allocation-count-diagnostics`)

- 분류: `diagnose`
- 병목: `memory-roundtrip`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_assembly.jl · ncalloc::Int = @allocations for item in nodebatch(...); noallocs(matrix)](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl)
- 학습에 쓰는 법: JIT 언어(Julia·JAX·Numba) 환경 스텝에서 스텝당 할당 0 을 계약으로 두고 자동 측정.
- 함정: 타입 불안정한 사용자 물리 함수가 할당을 일으키면 조립이 크게 느려진다 → 이 진단이 잡는다.

```
# Ignore allocation measurements while the sparse pattern is still
# growing: those allocations are initialization work
if allncallocs < num_cells(system.grid) / 2
    allncallocs = 0   # 격자 크기와 비례하지 않는 소수 할당은 병렬 고정비
```

