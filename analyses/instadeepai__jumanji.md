# instadeepai/jumanji — collection of JAX combinatorial optimization environments

22 JAX environments (TSP, CVRP, BinPack, Sudoku, etc.). Key points for speedup:
1. **static-shape-action-mask**: [tsp/env.py](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/environments/routing/tsp/env.py): `visited_mask.at[action].set(True)`, `action_mask = ~visited_mask`. Variable length as fixed shape + mask.
2. **AutoReset + Vmap**: [wrappers.py](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/wrappers.py): under vmap, `lax.cond` becomes a select, so the reset path is computed every step (JAX semantics). Costly if the reset is expensive.
No speed numbers. relevance partial.
