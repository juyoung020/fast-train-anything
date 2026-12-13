# Write tokenized output to a TensorStore (Zarr) columnar cache (data+offsets JaggedArray) while reading it, so training starts during cache build (`streaming-cache-quick-start`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- Repositories: 1

Also known as: Write tokenization results to a TensorStore (Zarr) columnar cache (data+offsets JaggedArray) while reading it at the same time so training starts even during cache construction, with a ledger to prevent reuse errors

## Cases

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- Evidence: [docs/design/Data-Loader-Design.md · Cache Design / Quick Start](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/docs/design/Data-Loader-Design.md), [src/levanter/store/jagged_array.py · JaggedArrayStore](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/store/jagged_array.py), [src/levanter/store/cache.py · build_or_load_cache](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/store/cache.py)
- Use in training: Do not wait for preprocessing as a separate stage - produce in the background and consume for training from the front.
- Pitfalls: Shuffling needs the total length, so it is incompatible with quick start (docs: logically impossible).

