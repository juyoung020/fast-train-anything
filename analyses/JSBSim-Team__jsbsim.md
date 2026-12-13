# JSBSim-Team/jsbsim analysis

## Overview
XML data-driven 6-DOF flight dynamics C++ library + Python bindings. One aircraft, CPU scalar execution. It is the ground-truth reference for our GPU port (jsbsim-f16-cuda), so "behavior that must be preserved in a port" is the key point. commit 7a99f43.

## Speed claims
Not in the repository. For reference (seed memo, measured in our repository): JSBSim 1.3.0 122k aircraft-frames/s with 1 process, 2.38M with 32 processes.

## Techniques
1. **Per-model execution rate**: `src/models/FGModel.cpp` `Run`: once every `rate` frames. FCS channel `execrate` (`FGFCS.cpp`).
2. **Function constant folding and caching**: `src/math/FGFunction.cpp`: operations with constant arguments are replaced with `FGRealValue` at load time, `cacheValue`.
3. **Table interpolation**: `src/math/FGTable.cpp` `GetValue`: endpoint clamp followed by linear search (O(n) stated in a comment). When porting, change the search to bisection or a uniform grid, but keep the clamping and interpolation formula identical.
4. **Fixed-dt multistep integration**: `src/models/FGPropagate.cpp`: by default Euler for rotation rates, AB2 for translational velocity, AB3 for position, and Buss/local linearization selectable for quaternions. 5 slots of derivative history.

## Verification
`check_cases/NASA_EOM_2015` (NESC case), `tests/` Python unittest (TestChannelRate etc.), CI build, coverage and CodeQL.

## Anti-patterns
Linear-search table: moved to the GPU as is, it causes branch divergence.

## Sources
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGModel.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGFCS.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGFunction.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGTable.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGPropagate.cpp
