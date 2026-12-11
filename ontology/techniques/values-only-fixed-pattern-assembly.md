# 희소 패턴은 메쉬당 1회, 뉴턴 반복마다 값만 쓰는 무원자 조립 (`values-only-fixed-pattern-assembly`)

- 분류: `thread-sync-reduction`
- 병목: `algorithmic-complexity`, `correctness-risk`, `lock-contention`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/fast_assembly.py · TangentPattern.from_mesh_cache, _gather_lists, _tangent_kernels](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/fast_assembly.py)
- 효과: claim: 깊이 8 접선 조립 1.35 s → 0.03 s; source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: RTX A6000
- 학습에 쓰는 법: 미분 가능 시뮬·FEM 기반 학습 환경에서 매 스텝 행렬 조립이 병목이면 구조(패턴)와 값을 분리해 COO·정렬·원자 연산을 없애고 결과를 비트 재현 가능하게 만든다.
- 함정: 값 기반 0 블록 가지치기(prune)는 패턴을 바꿔 이전 scatter 맵을 깨뜨린다 — 패턴은 연결성에서만 만들 것
- 함정: 지원 안 되는 설정은 fem.integrate 로 자동 후퇴하고 이유를 한 줄 로그

```
K.values <- 0
qp kernel      one thread per (element, QP)
element kernel one thread per (element, corner pair a <= b)
gather kernel  one thread per block r <= c of K: the element blocks summed
               in a fixed order, written to (r, c) and, transposed, to (c, r).
No atomics are used, so K is reproducible bit for bit from run to run and exactly symmetric.
```

