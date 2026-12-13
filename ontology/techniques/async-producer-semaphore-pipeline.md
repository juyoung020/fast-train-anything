# Split the producer Func into a separate task synchronized with the consumer by semaphore (overlap production and consumption, failure propagation via the task system) (`async-producer-semaphore-pipeline`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `latency-bound`
- Repositories: 1

Also known as: Split a producer Func into a separate task synchronized with the consumer via semaphores (overlapping produce/consume; failure propagation by the task system)

## Cases

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/AsyncProducers.cpp · GenerateProducerBody / InitializeSemaphores](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/AsyncProducers.cpp)
- Use in training: Overlap data decoding/preprocessing with the consuming (training) stage via a semaphore pipeline
- Pitfalls: Failure propagation for nested forks is unverified (comment); may deadlock on error

```
// Lowers semaphore initialization from a call to
// "halide_make_semaphore" to an alloca followed by a call into the
// runtime to initialize. ... depends on all semaphore
// acquires happening as part of the halide_do_parallel_tasks logic,
```

