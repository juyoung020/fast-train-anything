# Disable gc during top-level imports (saves minutes of startup with side-effect-heavy imports like SeqIO) (`disable-gc-during-import`)

- Category: `preprocessing-reduction`
- Bottleneck: `developer-time`, `python-overhead`
- Repositories: 1

Also known as: Disable gc during top-level import (saves minutes of startup with import-heavy side effects like SeqIO)

## Cases

### [google-research/t5x](../../analyses/google-research__t5x.md)

- Evidence: [t5x/disable_gc_during_import.py · gc_disabled_import, EXPERIMENTAL_DISABLE_GC_DURING_IMPORT](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/disable_gc_during_import.py)
- Effect: claim: can save minutes of startup time; source: t5x/disable_gc_during_import.py; conditions: libraries with heavy import side effects
- Use in training: Shorter startup for eval/restart jobs

