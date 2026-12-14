# Contract shape — `native/contract.yaml`, field by field

The contract is the planner's design, written for this project's reference and this GPU's lower bounds from `tfa sol`.
Rules and checks: `contract.md`. The example at the end is a small 2D particle simulation; it shows the shape of each field, and its kernel split fits that one problem only.

## Top level

| key | required | holds |
|---|---|---|
| `dims` | yes | name → integer or expression over other dims (`+ - * / ( )`); verification dims equal `spec.yaml` `problem_size` |
| `buffers` | yes | every device array of the step |
| `kernels` | yes | every launch: one slot each, filled by the module's worker |
| `setup` | no | kernels run once before the first step (initial state, parameter init) |
| `order` | yes | one training step (`fta_step`): kernel names and `{repeat: <dim>, name?, body: [...]}` |
| `events` | no | `{after, before}` for every read across streams |
| `flags` | no | techniques that `FTA_OFF=<name>` turns off |
| `l1_cases` | no | per-kernel cases checked against recorded truth |
| `modules` | yes | `<module>: {dir, owns_files, slots}`; module names: sim, obs, policy, algo, runner, datapath, verify |
| `unknowns` | no | numbers the design depends on, each with its measured value and source |
| `host_export_bytes_per_step` | no | bytes per training step the step loop may copy between host and device (observation export); default 0. The end measurement fails above it (B2) |

## Buffer

| field | meaning |
|---|---|
| `name` | buffer name (project glossary term) |
| `shape` | list of dims or dim expressions |
| `dtype` | f64 f32 f16 bf16 i64 i32 i16 i8 u64 u32 u16 u8 bool |
| `layout` | `row_major` (default), `soa`, `col_major`, `opaque` |
| `owner_module` | the one module whose kernels write it |
| `readers` | other modules that read it |
| `lifetime` | `persistent` (across steps), `iteration`, `step` |
| `truth` | recorded tensor it equals (`<fn>/in/<x>`, `<fn>/out/<pos>`, `l3/<name>`) |
| `init` | value of every element at start |
| `units` | raw or scaled, and the unit; required on buffers read by another module |
| `mutated_by` | kernels that write it; required on persistent integer counters |
| `doc` | one short line |

## Kernel

| field | meaning |
|---|---|
| `name`, `module` | kernel name and owning module |
| `slot` | slot kind from `ontology/cards/vocab.yaml` `slot_kinds` (integrator, contact, solve, elementwise, reduction, mlp, scan, optimizer, loss, ...) |
| `stream` | default `main` |
| `reads`, `writes` | buffer names |
| `launch` | `{kind: kernel\|library\|copy, over: [dim], block?, captured: true}` |
| `rng` | RNG sites it draws from (`<calling fn>.<method>`) |
| `parts` | fta-core parts it uses (`vocab.yaml` `parts`) |
| `loop` | optional: a dim the kernel iterates inside one launch (`loop: t_len`), replacing a `repeat` around it. Iteration `it` of an RNG site uses `fta_rng_at(rng_<site>, FTA_<K>_LOOP, it)`, which gives that iteration's own recorded draws (counts differ per call, a call the reference never made falls back to Philox); calls per step count the loop, except the sites listed under `rng_once`, which draw once per launch (a shuffle or a reset draw before the loop) and use `rng_<site>` with `FTA_<K>_ONCE_CALLS_PER_STEP`; L1 injects calls `c .. c+loop-1` of each site in one launch, so a case lists the rows of every iteration it checks (`obs_buf[9]: observe/out/0@9`); L2 records every row of the kernel's output buffers per launch |
| `phases` | optional, fused kernels and megakernels: names of the phases inside the kernel in run order (C identifiers, unique, at most 16). `tfa native new` wraps each phase of the slot skeleton in `FTA_REGION_BEGIN/END`; the end measurement's timeline pass builds with `FTA_REGIONS` and reports time per phase (`gap.json` `kernels[].phases`); the judge names the slowest phase |
| `flops`, `bytes` | work per launch, for `tfa sol` |
| `bound` | `memory`, `compute` or `latency` |
| `resources` | `{smem_bytes, regs_per_thread, threads}` for a designed tile; checked against the device |
| `doc` | `design: <choice>; predicted <µs>/step` once `tfa sol` has run |

## L1 case, module, unknown

- L1 case: `{name, module, run: [kernel], index, rng_calls: {site: call}, inputs: {key: truth}, expect: {key: truth}}`; keys `<buffer>` or `<buffer>[i]`, values truth names without a file.
- Module: `{dir, owns_files: [glob], slots: [kernel]}`; a module with slots gets one worker.
- Unknown: `{name, decides, value, measured_at}`; `value` comes from `.tfa/baseline/prof/summary.json` or `.tfa/sol.json`, and `measured_at` names that file.

## Example: 2D particles in a box

Reference: `n_env` boxes, each with `n_p` particles under gravity and random kicks, `substeps` Euler substeps per env step, wall bounces, a per-box energy statistic.
Design: the whole step is one kernel: a block per box keeps its particles in shared memory through all `t_len` env steps and their substeps (`loop: t_len`), and the energy statistic is reduced in the same kernel after a grid sync.

```yaml
dims:
  n_env: 4096
  n_p: 64
  substeps: 8
  t_len: 32

buffers:
  - {name: pos,    shape: [n_env, n_p, 2], dtype: f32, layout: soa, owner_module: sim, lifetime: persistent, truth: step_box/in/pos, units: "raw m"}
  - {name: vel,    shape: [n_env, n_p, 2], dtype: f32, layout: soa, owner_module: sim, lifetime: persistent, truth: step_box/in/vel, units: "raw m/s"}
  - {name: tick,   shape: [n_env], dtype: i32, owner_module: sim, lifetime: persistent, init: 0, mutated_by: [advance]}
  - {name: energy, shape: [t_len, n_env], dtype: f32, owner_module: sim, readers: [datapath], lifetime: iteration, truth: box_energy/out/0, units: "raw J"}
  - {name: energy_mean, shape: [1], dtype: f32, owner_module: sim, lifetime: iteration, truth: l3/energy_mean, units: "raw J"}
  - {name: energy_mean_n, shape: [1], dtype: i32, owner_module: sim, lifetime: iteration, init: 0}

kernels:
  - {name: init_box, module: sim, slot: elementwise, writes: [pos, vel], launch: {over: [n_env, n_p]}, rng: [init_box.uniform], parts: [philox, injected_rng]}
  - {name: advance, module: sim, slot: integrator, reads: [pos, vel, tick], writes: [pos, vel, tick, energy, energy_mean, energy_mean_n],
     launch: {over: [n_env], block: 64}, loop: t_len, rng: [step_box.normal], parts: [philox, injected_rng, reduce], bound: latency,
     resources: {smem_bytes: 1024, regs_per_thread: 48, threads: 64}, phases: [load, substeps, energy, stats],
     doc: "design: block per box, particles in smem across all env steps and substeps; grid sync, then the energy mean; span t_len x substeps x (integrate + bounce) + one reduction"}

setup: [init_box]

order:
  - advance

l1_cases:
  - {name: advance_step, module: sim, run: [advance], rng_calls: {step_box.normal: 0},
     inputs: {pos: step_box/in/pos@0, vel: step_box/in/vel@0}, expect: {pos: step_box/out/0@31, "energy[0]": box_energy/out/0@0, "energy[31]": box_energy/out/0@31}}

modules:
  sim:      {dir: sim,      owns_files: ["sim/**"],      slots: [init_box, advance]}
  datapath: {dir: datapath, owns_files: ["datapath/**"]}
  runner:   {dir: runner,   owns_files: ["runner/**"]}
  verify:   {dir: verify,   owns_files: ["verify/**"]}

unknowns:
  - {name: step_share_sim, decides: "the whole step as one kernel", value: "0.93", measured_at: .tfa/baseline/prof/summary.json}
```
