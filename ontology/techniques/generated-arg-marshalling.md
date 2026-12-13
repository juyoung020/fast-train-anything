# Generate and persistently cache per-signature Python for kernel arg setup and enqueue (removes per-arg interpretation overhead) (`generated-arg-marshalling`)

- Category: `launch-sync`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Generate per-signature Python code for kernel arg setup/enqueue and cache it persistently (removes per-arg interpretation overhead)

## Cases

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- Evidence: [pyopencl/invoker.py · generate_enqueue_and_set_args, invoker_cache (WriteOncePersistentDict)](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/invoker.py)
- Use in training: When calling small kernels often from Python, generate specialized arg-marshaling code to cut per-call cost

