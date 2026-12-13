# Ring all-reduce (reduce-scatter + all-gather) sends only 2(n-1)/n bytes regardless of rank count (`ring-allreduce-bandwidth-optimal`)

- Category: `parallelism-data`
- Bottleneck: `communication`, `memory-roundtrip`, `network-bandwidth`
- Repositories: 2

Also known as: One chunk per rank + split chunks into segments (minimum 2P) to overlap transfer and reduction with double buffering

## Cases

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/device/general/all_reduce.cuh · ncclGenkRun_AllReduce_Ring_Flow](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/general/all_reduce.cuh), [src/tuning/ring.cc · nSteps = 2*(nRanks-1)](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc)
- Use in training: Default for data-parallel gradient sync - the larger the bucket, the closer the ring gets to the bandwidth ceiling
- Pitfalls: The latency term grows with rank count -> with many nodes and small messages, tree (log2 nodes) wins

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- Evidence: [gloo/allreduce.cc · ring](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/gloo/allreduce.cc)
- Use in training: In gradient averaging for CPU multi-process training (distributed actors and learners), keep cache hits with a segment-size cap
- Pitfalls: maxSegmentSize must be rounded down to a multiple of the element size so it does not exceed the upper bound after rounding (the 10 -> 12 example in a code comment)
- Pitfalls: Scratch is zero-initialized so a short receive does not expose uninitialized bytes

```
// we split up a chunk into multiple segments (>= 2), and
// ensure we have one segment in flight while computing a reduction
// on the other. The segment size has an upper bound to minimize
// memory usage and avoid poor cache behavior.
const size_t numSegments = roundUp(std::max((totalBytes + (maxSegmentBytes - 1)) / maxSegmentBytes,
    (size_t)context->size * 2), (size_t)context->size);
```

