# simupy/simupy analysis

## Overview
A Python block-diagram dynamics simulation framework. A system has state equations, output equations and event equations, and `BlockDiagram.simulate` integrates with scipy `ode` (dopri5). commit 1c2c43a.

## Speed claims
None.

## Techniques
1. **Symbolic → CSE → numpy code**: `simupy/codegen.py` `process_funcs_to_print`: the `sp.cse(expr, order='none')` result is output as extra assignment statements, and a module file is generated with `ModuleNumPyPrinter`. simupy-flight's `kinematics.py` is a product of this.
2. **Symbolic Jacobian**: `systems/symbolic.py` `update_state_jacobian_function`.
3. **Event root finding**: `block_diagram.py`: detect an event sign change → `brentq` (xtol 2e-12) → restart after the state update.
4. **Predictive growth of the result buffer**: `SimulationResult.allocate_space`.
5. **Discrete dt → max_step**: the minimum dt of discrete blocks becomes the maximum step of the continuous integration.

## Use in training
Keep the equation definitions in one place as symbols and do CSE code generation (no hand porting): switching to a CUDA printer gives the same flow for kernel generation.

## Anti-patterns
The generated code is a scalar Python function + a scipy ode callback at every step → unsuitable for large-scale simulation.

## Sources
- https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/codegen.py
- https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py
- https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/systems/symbolic.py
