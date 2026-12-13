# Counter-based Philox/Threefry RNG (key + counter, no stored state) (`counter-based-rng`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `memory-bandwidth`
- Repositories: 2

Also known as: Graph-safe RNG from per-name deterministic seeds (sha256) + device tick counter

## Cases

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [nexus_uav/_src/core/seedtree.py · SeedTree.seed_for](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/seedtree.py), [docs/design/execution.md · sensor noise must dither per replay](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- Use in training: In graph-captured envs, base domain randomization and sensor noise on seed + device counter so each replay differs yet is reproducible
- Pitfalls: Python hash() is salted and differs per run, so use hashlib

```
def seed_for(self, name: str) -> int:
    digest = hashlib.sha256(f"{self.seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:4], "little")
```

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- Evidence: [pyopencl/clrandom.py · PhiloxGenerator, Random123GeneratorBase](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/clrandom.py), [pyopencl/cl/pyopencl-random123/philox.cl · (Philox)](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/cl/pyopencl-random123/philox.cl)
- Use in training: Generate randoms from per-entity (seed, step) counters for reproducible parallel resets/noise without RNG state buffers
- Pitfalls: Caller is responsible for counter management (exceeding counter_max)

