# Loss forward kernel writes gradients in place over the logit buffer; backward only scales by grad_output (skipped if 1.0) (`grad-in-forward-inplace`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: Loss forward kernel writes gradients in place into the logits buffer; backward only multiplies by the grad_output scalar (skipped if 1.0)

## Cases

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- Evidence: [src/liger_kernel/ops/cross_entropy.py · liger_cross_entropy_kernel (reuses X as gradient storage)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/cross_entropy.py), [src/liger_kernel/ops/fused_linear_cross_entropy.py · fused_linear_cross_entropy_backward](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_linear_cross_entropy.py)
- Use in training: Compute gradients of the final loss layer directly in forward to eliminate saved activations and the backward kernel
- Pitfalls: Overwrites caller-owned logits — branch preserving X when gradients are not needed (HAS_GRADIENTS)
- Pitfalls: torch.equal triggers a host sync (estimate)

```
# The forward pass reuses X as gradient storage.
# If cross entropy is the last layer, grad_output is 1.0. Skip the mul to save time
if not torch.equal(grad_output, torch.tensor(1.0, device=grad_output.device)):
    element_mul_kernel[(n_rows,)](...)
```

