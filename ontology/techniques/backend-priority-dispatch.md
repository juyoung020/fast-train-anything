# Each backend checks input conditions (dtype, head dim, bias, device) via not_supported_reasons; pick the first passing backend in priority order (`backend-priority-dispatch`)

- Category: `algo-selection`
- Bottleneck: `developer-time`, `tensor-core-underuse`
- Repositories: 2

Also known as: Auto-select the best kernel path per GPU architecture (sm80/86/89/90/120) / Each backend checks input conditions (dtype, head dim, bias, device) via not_supported_reasons; pick the first passing backend from the priority list

## Cases

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- Evidence: [xformers/ops/fmha/dispatch.py · _dispatch_fw_priority_list / _run_priority_list](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/dispatch.py), [xformers/ops/fmha/flash3.py · FwOp (not_supported_reasons)](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/flash3.py)
- Use in training: Keep multiple kernels in training code, auto-select by condition checks + priority, and record rejection reasons for diagnosis
- Pitfalls: May silently fall back to a slow backend — check the selected backend in logs

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- Evidence: [sageattention/core.py · sageattn (arch branch)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py)
- Use in training: Best path per machine by runtime branch

