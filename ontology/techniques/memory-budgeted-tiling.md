# Ray tile size fitted to the device memory budget (`memory-budgeted-tiling`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `pcie-transfer`
- Repositories: 1

## Cases

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [CHANGELOG.md · sim_rcs per-tile ray count capped by a constant that did not account for the size of a ray](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- Effect: claim: 2.69 s -> 0.23 s; source: CHANGELOG.md; conditions: RTX 3050 4 GB, 5x5 m plate 77 GHz
- Use in training: Compute batch and environment counts by a byte budget (element size x count)
- Pitfalls: If the cap is set only by count, a 4 GB card gets a 4.97 GB request -> silently slow through PCIe paging instead of failing

