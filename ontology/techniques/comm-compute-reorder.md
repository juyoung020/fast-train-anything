# Compiler scheduler hoists collectives and delays waits to overlap with independent compute (stops if peak memory grows) (`comm-compute-reorder`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: The compiler scheduler moves collectives earlier and waits later to overlap with independent compute (stops if peak memory grows)

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/comms.py · reorder_compute_for_overlap / reorder_communication_preserving_peak_memory / sink_waits / raise_comms](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/comms.py)
- Use in training: Hide all-gather and reduce-scatter behind compute in FSDP/DDP training
- Pitfalls: Off by default (reorder_for_compute_comm_overlap=False), and if runtime estimates differ per rank the order differs and deadlocks - align_runtime_estimations_across_all_distributed_ranks

```
Step 1: Given that we've currently scheduled comm N, we now schedule all compute nodes
    that are required for comm N + 1 but do not depend on comm N, to run at the same time with comm N.
... Stops moving a particular op if it reaches a point that would have increased the peak memory footprint.
```

