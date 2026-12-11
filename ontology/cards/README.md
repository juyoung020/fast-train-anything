# Module cards (native rebuild, v1 = RL + simulation)

Each card lists every ontology technique a module agent must review (spec §6.5: "review ALL techniques in your area").

## How cards are built
`tfa card build` (MCP `tfa_card_build`; Rust, `harness/src/cardbuild.rs`) reads `ontology/TECHNIQUES.md`, `ontology/index.json` and `ontology/repos/*.yaml`, then:
1. **Category default** — each of the 54 categories maps to one or more modules (e.g. `memory-layout` → sim, obs, policy; `launch-sync` → runner; `diagnose`/`measurement`/`verification` → verify).
2. **Keyword additions** — id, name and `training_use` are matched against per-module keyword lists (reward/reset → obs, checkpoint/logging → datapath, CUDA Graph/stream → runner, …). Modules are only added, never removed, so multi-assignment is the default. Short English keywords are anchored to word starts so substrings do not fire (`actor` not in `factor`, `critic` not in `critical`, `weight` not in `lightweight`, `loss` not in `lossless`, `eval` not in `evaluate`, `lock` not in `locality`; `network` only as policy/value/Q/actor/critic/target net).
3. **v2** — only when the *id* itself is LLM-specific (attention, KV, token, MoE, LoRA, decode/prefill, speculative, vocab, serving) or the category is `attention-kernels`/`kv-cache`/`speculative-decoding`. When only the description or the evidence repos are LLM-flavoured, the technique keeps its v1 modules and gets `v2` as an extra tag. `WEAKEN` lists ids that matched the LLM regex but are generic.
4. **none** — hand-listed in `NONE` with a reason (truly no training-speed effect in any domain).
5. Line text = the first repo's `training_use` (else the name), clipped to 20 words; groups = category, sorted by number of repos, then repos with speed claims; `evidence` = a repo with speed claims if any, else the first repo.

Fix a placement by editing `OVERRIDE`/`NONE`/`WEAKEN` (or `CAT`/`KW`) in `harness/src/cardbuild.rs`, `cargo build --release`, then `tfa card build` — never by hand-editing the generated files. Output is deterministic (sorted inputs; two runs give the same bytes).

## Files
- `card_map.yaml` — every id → `{modules, reason_if_v2_or_none}`, sorted.
- `sim.md obs.md policy.md algo.md runner.md datapath.md verify.md` — the 7 v1 module cards.
- `v2.md` — LLM-domain techniques (future v2 cards). `none.md` — inapplicable, with reasons.

## Counts (1904 ids)
| bucket | ids |
|---|---|
| sim | 1050 |
| obs | 540 |
| policy | 653 |
| algo | 510 |
| runner | 549 |
| datapath | 435 |
| verify | 313 |
| v2 (incl. tag-only) | 153 |
| none | 4 |

1346 ids sit in 2+ v1 modules. 1904 = TECHNIQUES.md (1904) ∪ index.json (1903): `kernel-attribute-dump` is only in TECHNIQUES.md and is carded.

## Coverage rule
`tfa card coverage` (MCP `tfa_card_coverage`) fails unless: every id in TECHNIQUES.md and index.json is in `card_map.yaml`; every card_map id is known; every id appears as a `- [ ] <id>` line in each card it lists; every bucket name is valid; every `none` has a reason. Run it after every `tfa build` + `tfa card build`. `tfa card <module>` prints a card.
