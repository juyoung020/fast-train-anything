# FTA glossary

The shared vocabulary of the user and FTA: one name per thing, used in these senses in what the user reads (REPORT.md, report.html, SPEC.md) and in FTA documents, contract fields, tool output and briefs. A project's own terms go in its SPEC.md `## Glossary`, same format.

## Core philosophy

1. The glossary uses the field's own words, one word per thing: the user knows them and they pull the domain knowledge the model already has.
2. One folder per module; only the contract types cross modules.
3. Code and runnable steps are the documentation; code has no comments.
4. Give one safe primitive instead of a rule about a risky pattern.
5. Enforce in design, types, lints and tests before prose and review.
6. Show verification artifacts: the speed chart, verify status and kill rate.
7. The planner owns strategy; workers and repairs do tactics.
8. Check invariants once at the boundary and trust them inside.
9. Decide hard-to-change things deeply; slot bodies are cheap to regenerate.
10. People review the spec and the results; machines check the code.
11. Each agent owns what it touches and leaves it clean.
12. Fix the part of the system that let a failure through before patching the output.
13. Plans, decisions and measurements live next to the code: SPEC.md and the ledger.
14. When bounds cannot separate two designs, build both and keep the faster.
15. Many tools behind, few in front: each role sees a small set.
16. Subtract as often as you add.
17. Open questions where strategy is decided; numbers close them.
18. Attack the hardware in a fixed order: GPU basics, GPU optimization order, GPU hardware terms below.

## GPU basics

- B1 Memory access patterns decide speed; the closest memory is the fastest and the smallest.
- B2 Data crosses PCIe once: inputs up at start, kernels only in the step loop, results down at the end.
- B3 Global memory is touched twice per step: read once at the start, written once at the end; everything in between lives in shared memory (scalars and small fixed arrays in registers), and local memory, which lives in global DRAM, carries 0 bytes.
- B4 Load, `__syncthreads()`, then compute from shared memory.
- B5 One thread per independent element, bounds-checked, enough threads to fill the GPU.
- B6 Know why the slow version is slow, with its number, before changing it.
- B7 A warp reads consecutive addresses (coalesced).
- B8 Threads of a warp take the same branch; per-element branches become selects or sorted work.
- B9 Transfers and independent work overlap on streams inside the captured graph.
- B10 One kernel per step: stages that need every block's results meet at a grid sync or cluster barrier inside the kernel, never at a kernel boundary (a global round trip).
- B11 When the step is latency-bound, its time is the span (the longest dependency chain of stages) times the per-stage latency: shorten the span first (fewer barriers, warp-level sync over block-level, independent stages overlapped, the chain's values kept in registers).
- B12 Be bolder. We can create something of our own. Don't be afraid to boil the ocean.

## GPU optimization order

- P1 Speed counts only on a build that passes verify and determinism.
- P2 Bound every kernel and work on the kernels that hold most of the gap.
- P3 Fix algorithm, fusion and layout before launch shape; instructions last.
- P4 Move bytes once, launch once, keep the host out of the step.
- P5 Local memory and spills are walls; a spilling kernel is never roofline-bound.
- P6 Fill the machine with coherent warps: at least one wave, coalesced, no divergence, tensor cores where verify allows.
- P7 Estimates are hypotheses; the end measurement decides.

## GPU hardware terms

**SM**: streaming multiprocessor, the unit that runs blocks (`sms`).
**Warp**: 32 threads that issue one instruction together (`warp_exec_pct`).
**Block**: threads of one launch that share one SM, shared memory and barriers (`threads_per_block`).
**Grid**: all blocks of one launch (`blocks`).
**Wave**: the blocks that run on all SMs at once (`waves`).
**Occupancy**: resident blocks per SM, a means to hide latency (`blocks_per_sm`).
**Register**: per-thread storage, the fastest memory (`regs`).
**Spill**: registers the compiler moves to local memory (`spill_bytes`).
**Local memory**: per-thread memory in DRAM behind L1 (`local_ws_bytes`).
**Shared memory**: on-chip memory of one block (`smem_bytes`).
**Span**: the longest dependency chain in a step, stages that each wait for the one before (work-span model; also called critical path length); its length times the per-stage latency is the step's floor when the work is too small to fill the GPU (`stages`).
**Bank conflict**: shared-memory accesses of a warp served one after another (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`).
**L1 cache**: per-SM cache shared with shared memory (`l1_free_bytes`).
**L2 cache**: cache shared by all SMs (`l2_roundtrip_bound_us`).
**Global memory**: device DRAM visible to all threads (`dram_bytes_per_step`).
**Coalescing**: a warp's loads merged into the fewest 32-byte sectors, 4 per 128-byte load (`sectors_per_request`).
**Divergence**: threads of one warp taking different branches one after another (`warp_exec_pct`).
**Tensor core**: the matrix-multiply pipe (`tensor_pct`).
**CUDA Graph**: the captured step, launched once per step (`launches_in_capture`).
**Stream**: an ordered queue of GPU work; streams may overlap (`co_resident`).
**Launch overhead**: fixed time per kernel launch (`launch_us`).
**PCIe transfer**: a copy between host and device (`host_transfer_bytes_per_step`).
**WDDM TDR**: the Windows watchdog that resets the driver after a long GPU submission (`TdrDelay`).

## Terms

**Reference**: the user's existing training program, frozen; its outputs are the truth.
**Native rebuild**: the reference is Python, so FTA records it and designs a new native program from the spec.
**In place**: the reference is already native, so it is the program: FTA changes its code on git branch `tfa` under the same measure, judge and repair loop (`.tfa/baseline/program.json`).
**Native program**: the Rust host and CUDA kernels FTA builds under `native/` from the spec and contract.
**Spec**: what the reference computes: step functions, state, RNG sites, sizes (`.tfa/baseline/spec.yaml`).
**Design record**: the project's SPEC.md: glossary and design, what each kernel computes and why, stating only what is true now, each normative claim with a step, and `## Rounds`, one entry per repair round (what changed, what was tried and dropped, the measured result) so later rounds build on kept ones and skip reverted directions (`SPEC.md`).
**Claim**: one normative bullet of a SPEC.md with a step that reproduces it (`[claim S-<n>]`).
**Step**: a small runnable program that reproduces one claim; exit 0 means it holds (`spec/steps/`).
**Contract**: the machine-readable design: dims, buffers, kernels, order, cases, modules (`native/contract.yaml`).
**Module**: a part of the native program that owns buffers and kernels, one worker each (`modules`).
**Kernel**: one launch with declared reads, writes, launch space and resources (`kernels`).
**Kernel slot**: the generated `.cu` file whose body a worker fills for one kernel (`slots`).
**Buffer**: device memory with one owner module and declared readers (`buffers`).
**Interface buffer**: a buffer read by a module other than its `owner_module`; it lists them in `readers` and states its units.
**Units**: what one stored number means: unit and scale (`units`).
**Training step**: one iteration of the training loop, the unit of step time (`fta_step`).
**Env step**: one environment transition of one env (`env_per_step`).
**Baseline**: the one start measurement of speed, profile, spec, truth and RNG draws (`tfa baseline`).
**Truth**: tensors recorded from the reference, read-only (`truth/`).
**External oracle**: an existing program's own check command, used as truth when the reference cannot be recorded (`--external-oracle`).
**Kernel test (L1)**: per-kernel check against recorded boundary tensors (`l1_cases`).
**Step test (L2)**: one whole training step from recorded state, compared tensor by tensor (`l2_outputs`).
**Rollout statistics test (L3)**: statistics over many training steps compared as distributions (`l3_buffers`).
**Training-outcome test (L4)**: training outcome over a full run at the reference's sample count (`train_eq`).
**Design lower bound**: the contract's kernels at the device's ceilings (`design_min_step_s`).
**Ideal lower bound**: the step's work at the device's ceilings, independent of the contract (`min_step_s`).
**predicted_us**: a kernel's design lower bound from `tfa sol`, raised in proportion when the kernels sum below the ideal step (`predicted_us`).
**Blocking unknown**: a number the design depends on, measured before the contract is generated (`unknowns`).
**Change request**: a contract change a person records in SPEC.md for the next first plan (`tfa contract request`).
**End measurement**: the one measurement after the build, per kernel predicted vs measured (`gap.json`).
**Planner**: the role that reads the reference and writes the living spec, steps and contract (`planner`).
**Worker**: the role that fills one module's kernel slots once (`worker`).
**Repair**: the role that resolves one verify failure or speed gap (`repair`).
**Variant**: one of at most two designs of one kernel; the end measurement keeps one (`FTA_VARIANT`).
**Ledger**: the project's append-only history of rounds and decisions (`.tfa/ledger.jsonl`).
**Judge**: the decision from measurements of what to do next (`tfa judge`).
**No-comments rule**: code FTA produces has no comments; reasons live in the living spec (`no_comments`).
