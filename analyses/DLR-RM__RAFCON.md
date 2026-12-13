# DLR-RM/RAFCON analysis

- Commit 9c51f9676e59478f8d105114d60a11dbe1fabaf5 / 213 stars / EPL-1.0 / relevance: none
- Hierarchical state-machine robot programming tool (DLR RMC). Concurrency states (Barrier/Preemptive) run as threads and join.
- Not relevant to training speedup. For reference: execution history is recorded via a queue + single consumer thread (`source/rafcon/core/execution/consumer_manager.py`), performance test `tests/performance/`.
- Source: https://github.com/DLR-RM/RAFCON/blob/9c51f9676e59478f8d105114d60a11dbe1fabaf5/source/rafcon/core/execution/consumer_manager.py
