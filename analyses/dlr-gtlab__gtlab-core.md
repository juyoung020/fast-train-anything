# dlr-gtlab/gtlab-core — relevance: none
A Qt/C++ workflow and data-model framework for DLR gas turbine research. No numerical speedup code.
The only point of reference: tasks run on a memento copy + QThreadPool and only the diff is merged (no locks during execution): `src/core/process_management/gt_taskrunner.cpp`.
Source: https://github.com/dlr-gtlab/gtlab-core/blob/eee986b379c1f4f3e2b88de6ef73306e527d566c/src/core/process_management/gt_taskrunner.cpp
