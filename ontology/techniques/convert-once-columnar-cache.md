# Convert sources (CSV, Excel) to Parquet once, skip if present, compress with lz4 (speed) or zstd (size) (`convert-once-columnar-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`, `serialization`
- Repositories: 2

Also known as: Convert raw data (CSV, Excel, etc.) to Parquet once, skip if present; compression lz4 (speed) or zstd (size) / Precompute VAE latents and text embeddings and cache them as tfrecord (load_tfrecord_cached)

## Cases

### [AI-Hypercomputer/maxdiffusion](../../analyses/AI-Hypercomputer__maxdiffusion.md)

- Evidence: [README.md · load_tfrecord_cached=True](https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/README.md), [src/maxdiffusion/pedagogical_examples/dataset_tf_cache_to_tfrecord.py · cache to tfrecord](https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/pedagogical_examples/dataset_tf_cache_to_tfrecord.py)
- Use in training: Compute frozen-encoder outputs once and store them

### [ImperialCollegeLondon/PyProBE](../../analyses/ImperialCollegeLondon__PyProBE.md)

- Evidence: [pyprobe/cyclers/basecycler.py · BaseCycler.process](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py)
- Use in training: Convert rollout/log data once into a columnar Parquet cache and read it with scan during training.
- Pitfalls: skips if the output exists even when the source changed (needs overwrite_existing)

```
compression_dict = {"uncompressed": "uncompressed", "performance": "lz4", "file size": "zstd"}
if not os.path.exists(str(self.output_data_path)) or self.overwrite_existing:
    pyprobe_dataframe.write_parquet(self.output_data_path, compression=compression_dict[...])
```

