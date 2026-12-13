# Finish tokenization, shuffling and fixed-length packing with Ray before training, store as tar shards; training loop only reads (`offline-pretokenize-shuffle-shards`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- Repositories: 1

Also known as: Finish tokenization, shuffling and fixed-length packing before training with Ray and store as tar shards, so the training loop only reads

## Cases

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- Evidence: [open_lm/datapreprocess/ray/tokenize_shuffle.py · BufferedShardWriter](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/datapreprocess/ray/tokenize_shuffle.py), [open_lm/utils/make_wds_manifest.py · main](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/utils/make_wds_manifest.py)
- Use in training: When training on text or trajectory data, tokenize and pack only once outside the GPU training process so the data loader does not starve the GPU.
- Pitfalls: Recording the sequence count per shard in manifest.jsonl means tars need not be scanned to compute dataset size during training
- Pitfalls: Flush only once the buffer fills buffer_size (1024) - global shuffle quality depends on Ray random_shuffle and the buffer size

