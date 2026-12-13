# gerlero/foamlib

## Overview
A Python library for OpenFOAM cases and files. A glue layer for attaching CFD to learning/optimization loops.

## Speed claims
README figure: reading a 1-million-cell volVectorField compared with competing packages (numbers only in the figure). `benchmark/benchmark.py` measures with timeit.repeat.

## Techniques
1. **Regex validation + NumPy bulk conversion** (`_parser.py`): confirm the number block with `_POSSIBLE_FLOAT`, then `np.fromstring(sep=" ")`; binary uses `np.frombuffer(...).copy()`.
2. **Binary writing** (`_encoding.py` `tobytes`).
3. **CPU-budget asynchronous execution** (`_cases/async_.py`): `max_cpus` reserved with `asyncio.Condition`, `run_all`.
4. **Slurm asynchronous submission** (`_cases/slurm.py`).

## Sources
- https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_files/_parsing/_parser.py
- https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_cases/async_.py
- https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/benchmark/benchmark.py
