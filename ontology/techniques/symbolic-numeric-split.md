# 희소 곱·분해의 기호 단계(패턴) 1회, 수치 단계만 반복 (`symbolic-numeric-split`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/gmg.py · bsr_mm compact → masked](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/gmg.py), [src/warp_wrapper/core/condensation.py · extend_bsr_pattern (Called once per mesh topology, cached)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/condensation.py), [src/warp_wrapper/core/jax_amg_solver.py · module docstring: expands the sparse pattern once per structure](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- 학습에 쓰는 법: 위상이 고정된 시뮬에서 희소 패턴·코어스 연산자 구조를 캐시하고 값만 갱신한다.

