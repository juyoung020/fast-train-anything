# marin-community/levanter — deterministic JAX LLM trainer

## Overview
A JAX+Haliax (named axes) trainer. The data-pipeline design document (`docs/design/Data-Loader-Design.md`) is especially valuable: it satisfies determinism, instant resume, quick start and random access at once.

## Techniques
1. **Streaming cache + quick start**: tokenization results are written as TensorStore columnar storage (JaggedArray: data+offsets) while being read at the same time → training starts before the cache is fully built.
2. **Asynchronous loader** (`data/loader.py`): asyncio producer, prefetch 32, buffer 64, device shards directly with `make_array_from_callback`, and a watchdog warning for slow stages.
3. **Pseudorandom permutation shuffle** (`data/_prp.py`): deterministic with no shuffle buffer, O(1) resume.
4. **scan microbatch accumulation** (`grad_accum.py`): (AccumStep, Microbatch) reshape + scan.
5. **Time + step checkpoint policy** (`checkpoint.py`).
6. Optimizer collection (Muon, SOAP, Kron, Sophia, ...).

## Measurement
A profiler flag traces the 5~105 step range and uploads to Perfetto.

## Use in training
Do RL replay and offline data preprocessing as "background cache production + consume from the front + permutation shuffle" too.

## Sources
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/docs/design/Data-Loader-Design.md
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/docs/Performance-Guide.md
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/loader.py
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/grad_accum.py
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/checkpoint.py
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/store/jagged_array.py
