# Fill instruction throughput/latency DB from ibench/asmbench microbenchmarks and import PMEvo results (`microbench-calibrated-machine-model`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Fill the instruction throughput/latency DB from ibench/asmbench microbenchmark measurements and import PMEvo results

## Cases

### [RRZE-HPC/OSACA](../../analyses/RRZE-HPC__OSACA.md)

- Evidence: [osaca/data/model_importer.py · microbenchmark result import](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/data/model_importer.py), [osaca/data/pmevo_importer.py · PMEvo port mapping import](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/data/pmevo_importer.py)
- Use in training: Design SIMD kernels based on the real instruction costs of the target CPU (Grace, Zen)

