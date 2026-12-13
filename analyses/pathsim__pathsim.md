# pathsim/pathsim

## Overview
A pure Python simulator in the block-diagram paradigm like Simulink. DAG/loop separation by graph analysis, Anderson-accelerated algebraic-loop solving, various adaptive and implicit solvers, events and checkpoints. relevance: partial.

## Speed claims
None.

## Techniques
1. **DAG level scheduling** (dag-level-scheduling, new): `utils/graph.py` `_assemble`.
2. **Anderson acceleration** (anderson-acceleration): `optim/booster.py` `ConnectionBooster`, `optim/anderson.py` lstsq-based mixing.
3. **Adaptive ESDIRK/RK** (adaptive-esdirk-error-control, new).
4. **Checkpoint restore** (step-checkpoint-restart): `simulation.py`.

## Sources
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/utils/graph.py
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/booster.py
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/anderson.py
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/simulation.py
