# Allocate transient arrays sized by arguments once per SDFG lifetime instead of per call (persistent); small arrays on stack (`persistent-transient-allocation`)

- Category: `memory-saving`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: Allocate temporary arrays whose size is set by arguments outside their scope once for the SDFG lifetime instead of per call (persistence), with small arrays on the stack

## Cases

### [spcl/dace](../../analyses/spcl__dace.md)

- Evidence: [dace/transformation/auto/auto_optimize.py · make_transients_persistent / move_small_arrays_to_stack](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py)
- Use in training: Allocate work buffers that are repeatedly allocated every training step once and reuse them
- Pitfalls: Arrays whose size changes at run time cannot be made persistent

