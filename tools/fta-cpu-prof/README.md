# fta-cpu-prof

CPU collector of fta-prof: stack samples of every thread of a target process, thread state per
sample (running / ready / waiting with a reason), oversubscription, context switches, page faults,
PMU counters when available, and CPython frames read out of process.

## Backends

| backend | when | how | target cost |
|---|---|---|---|
| `windows-etw` | Windows, elevated (`Auto`) or `BackendPref::Etw` | private ETW system-logger session written directly against the Win32 API (`StartTraceW`, `TraceSetInformation`, `OpenTraceW`, `ProcessTrace`, `ControlTraceW`): SampledProfile + CSwitch with kernel stack walks, ReadyThread, PMC counters on CSwitch | the target is never suspended |
| `windows-usermode` | Windows, not elevated, or `BackendPref::UserMode` | SuspendThread + GetThreadContext + own `.pdata` unwinder, states from `NtQuerySystemInformation` | suspends each walked thread for a few µs per tick |
| `linux-perf` | Linux | `perf_event_open` sampling with callchains, procfs fallback | kernel sampling |

`Auto` (the default) picks ETW when the process is elevated and falls back to the user-mode
sampler if the ETW session cannot start; `CpuReport::backend` says which one ran and why.

ETW details: running samples come from the kernel profile interrupt; waiting and ready time
come from exact CSwitch / ReadyThread transitions and are turned into samples on the `hz` grid,
so both Windows backends produce the same report shape. The waiting stack of an interval is the
stack walked when the thread is switched back in. CPython frames are read by a memory-only
poller thread and merged into the native stack by (thread, nearest timestamp). PMC counters
(cycles, instructions retired, LLC misses, branch mispredictions — whichever the CPU's profile
sources offer) are read on every context switch; the per-CPU delta is charged to the thread that
is switched out. Virtualisation-based security often hides the PMU; the report then says so in
`pmu.reason`. The sampling interval is a global kernel setting: it is set for the run and
restored afterwards.

## Python frames

| CPython | how the runtime is found | layout |
|---|---|---|
| 3.13, 3.14 | `PyRuntime` section (`_Py_DebugOffsets`) | offsets read from the target |
| 3.10, 3.11, 3.12 | `_PyRuntime` export of `python3XY.dll`, version from `Py_Version` or the DLL name | per-version offset tables (`pyframes::static_offsets`, Windows x64), checked against the interpreter↔thread-state back pointer before use |

Frame chains: 3.10 walks `PyFrameObject.f_back` (line from the 3.10 `co_linetable` byte pairs),
3.11/3.12 go through `tstate->cframe->current_frame`, 3.13+ use `tstate->current_frame`.
`tests/fixtures/py_offsets_probe.py` re-derives the 3.10–3.12 offsets from a live interpreter.
Free-threaded builds and Linux 3.10–3.12 report interpreter / native / CUDA time without Python
frame names.

## API

```rust
use fta_cpu_prof::{Cfg, Target, BackendPref, StopHandle};

// one shot: until the target exits or `duration` ends
let (report, samples) = fta_cpu_prof::profile(&Cfg { target: Target::Spawn(cmd), ..Default::default() })?;

// fta-prof collector entry: fills `session.cpu` and appends CPU findings
let report = fta_cpu_prof::collect(&cfg, &mut session)?;

// background run with an early stop (steady state reached, enough steps, …)
let running = fta_cpu_prof::start(Cfg { target: Target::Attach(pid), duration: Some(budget), ..Default::default() });
let stop: StopHandle = running.stop_handle();   // Clone + Send: give it to whoever decides
// … later, from any thread:
stop.stop();
let (report, samples) = running.join()?;       // or `running.stop()` = stop + join in one call
```

Stop handle semantics:
- `StopHandle::new()` can also be created first and passed in `Cfg::stop`; every clone controls the same run.
- `stop()` is idempotent and returns immediately; the collector notices it within one sampling
  period (user mode) or within 10 ms (ETW) and builds the report from what was collected.
- Attach mode: the target keeps running after the stop. Spawn mode: the spawned target is killed.
- `Running::join()` waits without stopping (run ends on `duration`, target exit or a `stop()` elsewhere).

`Cfg` fields: `target`, `hz` (10..=4000, default 1000), `duration`, `max_samples`, `max_frames`,
`python`, `pmu`, `env` (spawned target), `stop`, `backend` (`Auto` | `UserMode` | `Etw`).

## Findings

`CpuReport::findings()` emits `cpu-oversubscription`, `lock-contention` (locks and the GIL),
`host-sync-in-loop` (blocked in CUDA synchronize APIs), `data-loader-stall` (I/O waits),
`python-overhead` and `page-faults`. `techniques` are real ids of `ontology/techniques/*.md`,
ordered as `tfa query --bottleneck <b>` ranks them; `tests/ontology_ids.rs` fails if an id
disappears from the ontology. Confidence is higher for ETW (exact kernel transitions) than for
the sampled user-mode states.

## Tools

- `fta-cpu-prof run [--hz N] [--secs S] [--out DIR] [--backend auto|user|etw] -- <cmd…>` /
  `fta-cpu-prof attach --pid P [--secs S] [--interactive]` — writes `cpu_report.json`,
  `cpu.folded`, `cpu_wait.folded`, `session.json` and prints a summary.
- `fta-cpu-bench [--reps N] [--hz H] [--modes base,user,etw] [--scenarios busy1,allcores,oversub,lock,python] [--python PATH] [--out FILE]`
  — overhead benchmark: fixed work in the fixture (`fta-cpu-fixture work|worklock`,
  `tests/fixtures/py_work.py`), the profiler attached before the timed region, modes interleaved
  per repetition; prints median / min / max work time, overhead vs. the unprofiled median and the
  spread of paired per-repetition ratios. The `etw` mode needs an elevated shell.

## Tests

`cargo test -p fta-cpu-prof --release` runs fixture processes end to end (busy loop, lock
contention, sleeping thread, oversubscription, attach + budget, stop handle, Python frames for
every CPython 3.10–3.14 found via `py -0p`, uv's installs or `FTA_TEST_PYTHONS`). The ETW tests
run only when the test process is elevated.
