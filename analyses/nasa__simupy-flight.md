# nasa/simupy-flight analysis

## Overview
A 6-DOF flight simulation on SimuPy. `Planet` (kinematics, gravity, atmosphere, wind, geodesy) and `Vehicle` (inertia, aerodynamics, control callbacks). commit 70754e6.

## Speed claims
None.

## Techniques
1. **Symbolic derivation → CSE-generated kinematics**: `simupy_flight/kinematics.py` is the code generated from `derivation/direct_eom.ipynb` (common subexpressions x0…x16).
2. **DAVE-ML → code**: `parse_daveml.py`: XML expressions to SymPy, tables with `ndsplines.make_interp_spline`, module output with `simupy.codegen.ModuleNumPyPrinter`. The F-16 (NESC S119) model goes through this path.
3. **Quaternion-norm control c_q**: input [6] enters the quaternion derivative equation as a `c_q*q_i` term.

## Verification
Implements NESC 6-DOF atmospheric cases 1~13, with plot comparison against `NESC_data/` reference trajectories + per-column isclose with `regression_data/case_XX.npz` (atol 1e-8~2.5e-7, rtol 1e-7~1e-9). Good for use as the ground-truth comparison reference for a fast flight simulation for training (e.g., a GPU F-16).

## Sources
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/kinematics.py
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/parse_daveml.py
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/__init__.py
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/nesc_test_cases/nesc_testcase_helper.py
