# Mark hot paths @nogc pure to forbid GC allocation (`nogc-hot-path`)

- Category: `memory-layout`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: Mark hot paths @nogc pure to enforce a ban on GC allocation

## Cases

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- Evidence: [source/opencopter/math/vectorarray.d · @trusted @nogc ... pure nothrow operators](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/vectorarray.d), [source/opencopter/inflow/huangpeters/package.d · @nogc package auto to_eliptical](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/package.d)
- Use in training: In GC-language sims, block allocation in the step path with compiler attributes to remove latency spikes.

