# alopezrivera/huracan (relevance: none)

- An educational package for 0-dimensional air-breathing engine cycle analysis (GPL-3.0, commit `eed2a8b6`). Each component uses closed-form isentropic relations (`huracan/thermo/processes.py`), and the system runs only once in stream order (`huracan/engine.py` `system.run`). No iterative solve, parallelization or caching.
- Verification: in `tests/verification/*`, per-component total temperature and pressure are compared with reference values (within 0.1% error).
- Not related to training speedup. It is usable as a cheap thrust approximation model for flight environments (estimated).
- Source: https://github.com/alopezrivera/huracan/blob/eed2a8b6bd17b0325bad65ef3e89907d989ae172/huracan/engine.py
