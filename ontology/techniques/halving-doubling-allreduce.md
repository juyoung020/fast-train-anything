# Recursive vector halving and distance doubling (reduce-scatter) + reverse all-gather: all-reduce in 2·lg(P) steps (`halving-doubling-allreduce`)

- Category: `algo-selection`
- Bottleneck: `communication`, `latency-bound`
- Repositories: 1

Also known as: all-reduce in 2 x lg(P) steps by recursive vector halving and distance doubling (reduce-scatter) + a reverse-order all-gather

## Cases

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- Evidence: [docs/algorithms.md · allreduce_halving_doubling](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/algorithms.md), [gloo/allreduce_halving_doubling.h · AllreduceHalvingDoubling](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/gloo/allreduce_halving_doubling.h)
- Use in training: Halving-doubling, with fewer steps, on high-latency networks (TCP) and the ring on low-latency high-bandwidth ones
- Pitfalls: If P is not a power of two, extra block handling is needed

