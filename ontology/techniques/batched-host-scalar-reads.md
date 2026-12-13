# Gather CUDA tensor bool()/isinf check values into one D2H copy at trace start; checks read the copy (`batched-host-scalar-reads`)

- Category: `launch-sync`
- Bottleneck: `host-sync`
- Repositories: 1

Also known as: Gather the bool() and isinf check values of CUDA tensors into a single D2H copy at trace start and have checks read the copy

## Cases

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/_host_values.py · host / absorbs / _copy](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/_host_values.py), [optiland/surfaces/surface_group.py · _host_value_scope](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/surface_group.py), [tests/test_host_values.py · test_a_cuda_trace_does_not_wait_in_the_batched_checks](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/tests/test_host_values.py)
- Use in training: Bundle the branch-scalar reads (.item, bool) of a GPU training loop into one at the start of a step to bring synchronizations down to 1
- Pitfalls: Changing that tensor in place within the scope makes the copy stale (forbidden rule)
- Pitfalls: The requires_grad value always takes the applied path without a host read

```
# On a CUDA device, each such check copies the value to the host, and the copy waits until
# the device has done all queued work. The scope copies the values of these checks to the host
# in one device-to-host copy, and the checks read the copies.
```

