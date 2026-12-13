# Differentiate the full response with JAX AD, validated against finite differences (`ad-response-sensitivity`)

- Category: `differentiation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Differentiate the whole response with JAX AD, validated against finite differences

## Cases

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- Evidence: [feniax/intrinsic/dynamicAD.py · dynamic response AD path](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dynamicAD.py), [feniax/systems/intrinsicADShard.py · AD + shard combination](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/intrinsicADShard.py)
- Use in training: Get sim response gradients w.r.t. design/policy parameters via AD for gradient-based optimization or differentiable-sim training.

