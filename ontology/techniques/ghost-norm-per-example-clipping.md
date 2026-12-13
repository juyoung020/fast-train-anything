# custom_vjp computes only per-example gradient norms in backward (no per-example gradients), two-pass DP-SGD (`ghost-norm-per-example-clipping`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-capacity`
- Repositories: 1

Also known as: custom_vjp computes only per-example gradient norms during backprop (no per-example gradients materialized), two-pass DP-SGD

## Cases

### [google/paxml](../../analyses/google__paxml.md)

- Evidence: [paxml/sgf.py · GhostClippingDpSgdStochasticGradient](https://github.com/google/paxml/blob/29db6850c30b57c92a0bc9d324ee7f73f9e63add/paxml/sgf.py), [paxml/ghostnorm/README.md · generic_wrapper.WrappedGhostNorm](https://github.com/google/paxml/blob/29db6850c30b57c92a0bc9d324ee7f73f9e63add/paxml/ghostnorm/README.md)
- Use in training: Training needing per-example gradient norms (DP, example weighting) without Bx memory

