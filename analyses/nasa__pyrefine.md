# nasa/pyrefine analysis

## Overview
A driver that repeats refine (metric-based mesh adaptation) + FUN3D/SFE as PBS cluster jobs. A cycle = flow solve → compute the next complexity → early-termination decision → refine. relevance: partial.

## Speed claims
None.

## Techniques
- **Complexity continuation schedule** (`controller/smooth_transition.py`): 5 fixed stages + doubling over 4 transition stages. Mitigates solver instability from shock movement.
- **Stage switching based on output convergence** (`controller/monitor_quantity.py`): if the relative error versus the previous 2 stages is < 1 %, complexity doubles, up to 20 stages.
- **Resource requests proportional to problem size** (`adaptation_driver.py` `_set_node_request_size`).
- **Adjoint-based goal-oriented adaptation** (`refine/goal_oriented.py`, `simulation/fun3d_adjoint.py`).
- multiscale is `refmpi loop current next complexity --norm-power p --interpolant mach`.

## Verification
- pytest, GitLab CI.

## Sources
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/smooth_transition.py
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/monitor_quantity.py
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/adaptation_driver.py
- https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/refine/multiscale.py
