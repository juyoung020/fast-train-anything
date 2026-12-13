# nasa/cape

## Overview
CFD run management (run matrix → case folders → PBS/Slurm submission → per-phase run and restart → databook → report → archive). The computation belongs to external solvers, so relevance is partial: the pre- and post-processing reduction techniques are the point.

## Speed claims
None.

## Techniques
1. **C-extension I/O** (`src/capec_CSVFile.c`, `src/capec_Tri.c`): row-count prefactor → NumPy preallocation.
2. **Case state cache** (`cape/cfdx/cntl.py::CaseCache`).
3. **Phase restart + stop file** (`cape/cfdx/casecntl.py`, `CAPE-STOP-PHASE`).
4. **Per-phase archiving** (`cape/cfdx/archivist.py`: clean / archive / skeleton, tar).
5. **RBF response surface** (`cape/dkit/rdb.py`).

## Verification and measurement
`run_capetest.sh`. No benchmarks.

## Anti-patterns
Nothing in particular.

## Sources
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/capec_CSVFile.c
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/cntl.py
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/casecntl.py
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/archivist.py
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/dkit/rdb.py
