# contract.yaml — the planner's design, the workers' boundary

Type: `harness/src/contract_types.rs` (`deny_unknown_fields` everywhere: a typo fails parsing).
Full example: `harness/tests/fixtures/cartpole_ppo/contract.yaml`. Checked by `tfa contract check`,
turned into code by `tfa native new` (generated files are never edited by hand: change the contract, regenerate).

## Sections

| key | content |
|---|---|
| `dims` | name -> integer or expression (`+ - * / ( )` over other dims). Verification dims must equal `spec.yaml` `problem_size` |
| `buffers` | `{name, shape: [dim], dtype, layout: row_major\|soa\|col_major\|opaque, owner_module, readers: [module], lifetime: persistent\|iteration\|step, truth?, init?, doc?}` — one owner (the only writer module) |
| `kernels` | `{name, module, slot, stream: main, reads, writes, launch: {kind: kernel\|library\|copy, over: [dim], block?, captured: true}, rng: [site], parts: [part], flops?, bytes?, bound?: memory\|compute\|latency, doc?}` |
| `setup` | kernels launched once, eagerly, before the first step (parameter init, initial env reset); RNG call 0 of their sites |
| `order` | one training step: kernel names and `{repeat: <dim>, name?, body: [...]}`; the repeat index is passed to the kernels |
| `events` | `{after: kernel, before: kernel}` for every read across streams |
| `flags` | `{name, module, technique_ids, class: perf\|numerics\|algorithm, doc?}` — each can be turned off with `FTA_OFF=<name,...>` |
| `l1_cases` | `{name, module, run: [kernel], index: 0, rng_calls: {site: call}, inputs: {key: truth}, expect: {key: truth}}` |
| `modules` | `<module>: {dir, owns_files: [glob], slots: [kernel]}` — a module without slots gets no worker |

- `slot`: one of `ontology/cards/vocab.yaml` `slot_kinds`. The kernel file opens with that kind's technique menu.
- `parts`: names from `vocab.yaml` `parts` (fta-core).
- `rng`: spec rng site names (`<calling fn>.<method>`). Under verification the site's recorded draws are injected (`injected_rng`); otherwise Philox.
- L1 keys: `<buffer>` or `<buffer>[i]` (row i of the first dim). Values: truth tensor names without a file (`physics_step/in/state@0`), so one case serves seed 0 and every held-out seed.
- Starting state (`initial-state` rule): every persistent buffer a kernel reads has either `init: <number>` (every element, e.g. Adam moments 0, step counters 1), or both a `truth: <fn>/in|out/<x>` (its recorded value at call 0; L2 stages it) and a `setup` kernel that writes it (training from scratch). Setup kernels draw call 0 of their RNG sites, so the step's first draw of a shared site (e.g. `reset_done.uniform` after the initial reset) is call 1.
- L2 and fused multi-call kernels: a kernel that does the work of several reference calls (every substep of every env) exposes them for L2 through a buffer with `truth: <fn>/out/<x>` holding R of that call's tensors, laid out in the reference's call order (e.g. `[n_env, frames, …]` when the reference steps env 0's frames, then env 1's); it is recorded after each launch of its last writer and split into calls `launch*R + j`. A state buffer `[n_env, …]` with `truth: <fn>/in/<x>` (one env per call) starts L2 from the first training call of each env.
- Fuse wherever it pays: one kernel per reference function is a smell, not the goal. Boundaries of L1 cases must still be buffers.
