# jbussemaker/GNC-SysML-v2-Demo — relevance: partial
commit `c62af23ed2189337068b2210ba9a0bba9e2a58fb` · MIT.
A two-objective GNC system architecture optimization problem (type and number of sensors, computers and actuators, and their connections) implemented with SysML v2 + ADORE (accompanying an IEEE SYSCON 2026 paper).
- `reference_optimization.py`: solves the SBArchOpt GNC reference problem with pymoo NSGA-II (pop 50, 20 generations) and outputs the Pareto front (mass vs log10 failure rate).
- `evaluator.py`: computes mass and failure rate from the SysML model; the failure rate recursively enumerates [normal, failed] combinations.
- Verification: SysML implementation result = reference implementation result (README). No speed techniques. New technique id: nsga2-pareto.
Source: https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/reference_optimization.py , https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/README.md
