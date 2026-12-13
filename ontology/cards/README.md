# Module cards (native rebuild, v1 = RL + simulation)

Each v1 module card opens with a concise GPU engineering briefing (role and time breakdown, key design decisions with 1–3 technique ids and "Use when" lines, one compact line of what fta-core parts and the skeleton already build in, and a `tfa onto search` pointer), followed by the full `## Reference` index.

`tfa card <module>` prints the briefing (`<= 80` lines). `tfa card <module> --all` prints the full reference card.

## How cards are built
`tfa card build` (`harness/src/cardbuild.rs`) reads `ontology/cards/briefs.yaml`, `ontology/cards/vocab.yaml`, `ontology/TECHNIQUES.md`, `ontology/index.json`, and `ontology/repos/*.yaml`:
1. **Briefing** — validates every v1 module entry in `briefs.yaml` (every cited technique id exists and is active on that module; every backticked part, generator feature, or harness tool exists in `vocab.yaml`) and renders the briefing header of each v1 card.
2. **Category default and keyword additions** — classifies new techniques across the 7 v1 modules (`sim`, `obs`, `policy`, `algo`, `runner`, `datapath`, `verify`), `v2`, and `none`, preserving existing `card_map.yaml` assignments on incremental runs (`tfa card rebuild` reclassifies all ids).
3. **Reference section** — groups every technique assigned to the bucket by category, ordered by repo count and speed-claim evidence.

Edit `ontology/cards/briefs.yaml`, `ontology/cards/placement/*.yaml`, or `harness/src/cardbuild.rs`, rebuild `harness`, and run `tfa card build`. Output is deterministic.

## Files
- `briefs.yaml` — curated per-module briefing data for the 7 v1 modules.
- `vocab.yaml` — frozen vocabulary of fta-core parts, generator features, slot kinds, and harness tools.
- `card_map.yaml` — sorted technique id -> `{modules, reason_if_v2_or_none?}` map.
- `sim.md obs.md policy.md algo.md runner.md datapath.md verify.md` — generated v1 module cards (briefing + reference).
- `v2.md`, `none.md` — LLM-domain and inapplicable technique reference buckets.
- `placement/*.yaml` — placement of every v1 card id onto `part:*`, `generator:*`, `slot:*`, `repair:*`, `harness:*`, `v2`, or `none`.

## Coverage rules
- `tfa card coverage` checks that every technique id in `TECHNIQUES.md` and `index.json` is in `card_map.yaml` and in each card it lists, every `none` carries a reason, and `briefs.yaml` passes validation.
- `tfa card coverage --placement` checks that every v1 card id is placed in `placement/<module>.yaml` using valid `vocab.yaml` / `fta-prof` names, every `part:<p>` placement is in `native/fta-core/parts/<p>.yaml` `embeds`, and cross-card placements have zero conflicts.
