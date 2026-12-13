# mathLab/BladeX
Parametric propeller-blade shape generation (OpenCASCADE → IGES/STL). No speedup techniques, relevance none.
Anti-pattern: `bladex/ndinterpolator.py::reconstruct_f` accumulates the output with a Python double loop after computing the weight matrix (one matrix-vector product would do).
Source: https://github.com/mathLab/BladeX/blob/416ce2a9cc7f6028ed7212c0d34f3b269817e883/bladex/ndinterpolator.py
