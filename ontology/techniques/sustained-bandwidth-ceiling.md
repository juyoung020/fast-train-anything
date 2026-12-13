# Sustained memory bandwidth ceiling: arrays 4x+ cache size, skip first iteration, best time (bytes per kernel: 2/2/3/3 arrays) (`sustained-bandwidth-ceiling`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `memory-bandwidth`
- Repositories: 1

Also known as: Define the sustained memory-bandwidth ceiling with arrays 4x+ cache, first iteration excluded, best time (bytes per kernel 2, 2, 3, 3 arrays)

## Cases

### [jeffhammond/STREAM](../../analyses/jeffhammond__STREAM.md)

- Evidence: [stream.c · STREAM_ARRAY_SIZE, bytes[4], main (for k=1; k<NTIMES)](https://github.com/jeffhammond/STREAM/blob/6703f7504a38a8da96b353cadafa64d3c2d7a2d3/stream.c)
- Use in training: Judge remaining headroom for CPU env sim and replay-buffer processing via 'bandwidth efficiency = measured bytes/time / STREAM Triad'
- Pitfalls: Write-allocate (RFO) traffic is not counted; actual bus traffic is 1.5x for Copy/Scale and 1.33x for Add/Triad
- Pitfalls: Sizes near powers of two cause cache-set conflicts; adjust array spacing with OFFSET
- Pitfalls: Initialization must be parallel so NUMA first touch places memory on each socket

```
(a) Each array must be at least 4 times the size of the available cache memory.
static double bytes[4] = { 2*sizeof(STREAM_TYPE)*N, 2*..., 3*..., 3*... };
for (k=1; k<NTIMES; k++) /* note -- skip first iteration */
#pragma omp parallel for
for (j=0; j<STREAM_ARRAY_SIZE; j++) a[j] = 1.0;   // parallel first touch (NUMA placement)
```

