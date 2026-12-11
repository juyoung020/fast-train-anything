# instadeepai/jumanji — JAX 조합 최적화 환경 모음

22개 JAX 환경(TSP·CVRP·BinPack·Sudoku 등). 고속화 관점 요점:
1. **static-shape-action-mask** — [tsp/env.py](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/environments/routing/tsp/env.py): `visited_mask.at[action].set(True)`, `action_mask = ~visited_mask`. 가변 길이를 고정 형상 + 마스크로.
2. **AutoReset + Vmap** — [wrappers.py](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/wrappers.py): `lax.cond`가 vmap 아래에선 select가 되어 리셋 경로가 매 스텝 계산된다(JAX 의미론). 리셋이 비싸면 비용.
속도 수치 없음. relevance partial.
