# Choose by batch size between activation-parallel (amortize 2-bit weight unpacking over many activation rows) and weight-parallel (many weight rows per call) (`weight-vs-activation-parallel-unpack`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `instruction-throughput`
- Repositories: 1

Also known as: Choose by batch size between 'activation parallel', which spreads the 2-bit weight unpacking cost across several activation rows, and 'weight parallel', which handles several weight rows in one call

## Cases

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- Evidence: [src/ggml-bitnet-mad.cpp · ACT_PARALLEL](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/ggml-bitnet-mad.cpp), [src/README.md · Weight & Activation Parallelism](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/README.md)
- Effect: claim: 2048³ GEMM 173.2ms -> 93.3ms (activation parallel); source: src/README.md; conditions: AMD EPYC 7V13 1 thread
- Use in training: Amortize the decode cost of compressed weights by reusing them along the batch axis
- Pitfalls: At batch 1 (GEMV) weight parallel is faster - the default (activation parallel) is not best in every case

```
#define ROW_BLOCK_SIZE 4
#define COL_BLOCK_SIZE 128
#define PARALLEL_SIZE 4
```

