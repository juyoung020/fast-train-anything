# Generic software pipelining (scf.for): assign stage numbers to loop body ops and rewrite into prologue, steady state, epilogue (`modulo-scheduled-loop-pipelining`)

- Category: `async-pipelining`
- Bottleneck: `latency-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Generic software pipelining (scf.for) that assigns stage numbers to loop-body ops and rewrites into prologue/steady state/epilogue

## Cases

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- Evidence: [mlir/lib/Dialect/SCF/Transforms/LoopPipelining.cpp · LoopPipelinerInternal (verifySchedule, emitPrologue, createKernel, emitEpilogue)](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/SCF/Transforms/LoopPipelining.cpp)
- Use in training: Assign stages in loop-based sim kernels so loading the next step's data overlaps current compute
- Pitfalls: The schedule (which op in which stage) must come from the caller — Triton/IREE put loads in early stages and MMA in later ones
- Pitfalls: Epilogue predication needed if iteration count is below stage count

```
/// Compute unrolled cycles of each op (consumer) and verify that each op is
/// scheduled after its operands (producers) while adjusting for the distance
/// between producer and consumer.
```

