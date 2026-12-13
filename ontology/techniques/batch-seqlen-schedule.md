# Sequence length warmup: increase length linearly over the first 30% (keep multiples of 8) (`batch-seqlen-schedule`)

- Category: `training-loop`
- Bottleneck: `compute-bound`, `sample-efficiency`
- Repositories: 2

Also known as: Schedule that grows batch size, max sequence length and attention window as training progresses / Sequence-length warmup - increase length linearly during the first 30% (kept a multiple of 8)

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/schedule.py · schedule](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/schedule.py), [records/track_1_short/2025-11-29_BatchSizeSchedule/README.md · README](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-11-29_BatchSizeSchedule/README.md)
- Use in training: Many steps with small batches and short context early, grow later to reduce gradient noise.
- Pitfalls: each shape change adds graph/compile keys — keep stages few.

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- Evidence: [composer/algorithms/seq_length_warmup/seq_length_warmup.py · set_batch_sequence_length](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/seq_length_warmup/seq_length_warmup.py)
- Effect: claim: ~1.5x; source: composer/algorithms/seq_length_warmup/README.md; conditions: GPT-2 125M
- Use in training: Make the early LLM phase cheap with short sequences.

