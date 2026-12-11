# AMG 계층을 재사용하다 반복 수가 문턱을 넘으면 재구축 (`preconditioner-reuse-rebuild-threshold`)

- 분류: `warm-start-continuation`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/jax_amg_solver.py · REBUILD_THRESHOLD = 500](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py), [src/warp_wrapper/core/amgx_solver.py · _amgx_solvers singleton pool (block_dim, config_type)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/amgx_solver.py)
- 학습에 쓰는 법: 뉴턴/시간 스텝마다 행렬이 조금씩 바뀌는 시뮬에서 전처리기 셋업을 매번 하지 말고, 반복 수로 노후도를 재서 필요할 때만 다시 만든다.

```
# A reused hierarchy that needs this many Krylov iterations has drifted too far
# from the current tangent.  Rebuild before the following solve.
REBUILD_THRESHOLD = 500
```

