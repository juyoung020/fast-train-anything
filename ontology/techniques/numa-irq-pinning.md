# Pin communication processes to the NUMA node attached to the NIC, NIC interrupts on the same node (`numa-irq-pinning`)

- Category: `cpu-parallel`
- Bottleneck: `cache-miss`, `latency-bound`
- Repositories: 1

Also known as: Pin communication processes to the NUMA node the NIC is attached to and route NIC interrupts to the same node

## Cases

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- Evidence: [docs/latency.md · NUMA locality](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/latency.md)
- Effect: claim: Without TSO 10Gb/s at 100% CPU vs with TSO 40Gb/s (line rate) at 30% CPU (anecdote); source: docs/latency.md; conditions: High-bandwidth NIC TCP
- Use in training: Pin data-loader and actor processes to the same NUMA node as the GPU and NIC
- Pitfalls: numactl alone is not enough - interrupts must be pinned too via /proc/irq/*/smp_affinity

