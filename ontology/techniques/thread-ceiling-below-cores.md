# Kernel thread cap = 3/4 of pool width; using all logical cores lets one background task delay the closing barrier (`thread-ceiling-below-cores`)

- Category: `thread-sync-reduction`
- Bottleneck: `straggler`, `thread-oversubscription`
- Repositories: 1

Also known as: Kernel thread cap = 3/4 of pool width — using all logical cores lets a single background task delay the closing barrier

## Cases

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [pterasoftware/_aerodynamics_functions.py · get_kernel_thread_ceiling](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py)
- Effect: claim: Fastest width in all tested non-idle conditions (numbers unpublished); source: pterasoftware/_aerodynamics_functions.py; conditions: Repo description
- Use in training: On the same machine as the training process (GPU driver, logger, data threads), do not spread CPU sim threads over all cores — barrier delays.
- Pitfalls: Numbers only in comments, measurement data unpublished

```
A team that claims every logical processor stalls on its closing barrier whenever anything
else on the machine wants CPU time, because the scheduler delays one member and the
barrier waits for that laggard. Three quarters leaves enough slack to absorb
realistic background bursts, and it costs nothing where it binds, having measured as
the fastest width in every non-idle condition tested.
```

