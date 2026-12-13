# Disk-cache generated tables as msgpack+zlib, regenerate automatically on resolution change (`versioned-table-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Cache generated tables on disk with msgpack+zlib, regenerate automatically when resolution changes

## Cases

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- Evidence: [Web/coolprop/Tabular.rst · HOME/.CoolProp/Tables, single_phase_logph.bin.z](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/Tabular.rst)
- Use in training: Eliminate table-generation cost at training start via cache, invalidated by config hash
- Pitfalls: Disk cache keeps only the last resolution per fluid -> alternating resolutions regenerates every time

