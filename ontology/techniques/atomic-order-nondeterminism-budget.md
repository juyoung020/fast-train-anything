# Allow ~1e-15 differences from GPU atomicAdd ordering; bitwise match via a separate build option (`atomic-order-nondeterminism-budget`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Tolerate GPU atomicAdd order differences at ~1e-15, with bit-identity as a separate build option

## Cases

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [CHANGELOG.md · RADARSIMX_DEVICE_PARITY build option](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- Effect: claim: The bit-identical build is about 1.7x slower; source: CHANGELOG.md; conditions: Off by default
- Use in training: Separate a slow build flag for determinism checks from the fast default build

