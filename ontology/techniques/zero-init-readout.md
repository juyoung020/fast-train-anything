# Zero-initialize readout layer and query (`zero-init-readout`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Initialize the readout layer and query to zero

## Cases

### [microsoft/mup](../../analyses/microsoft__mup.md)

- Evidence: [mup/layer.py · MuReadout(readout_zero_init)](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/layer.py)
- Use in training: As width grows the initial output must approach 0 to match the muP limit - consistent with zero-initializing the policy head.
- Pitfalls: README - if breaking attention symmetry is needed, initialize the relative position bias with nonzero variance

