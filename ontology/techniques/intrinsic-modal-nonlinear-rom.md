# Nonlinear ODE in intrinsic (velocity, strain) coordinates projected on linear FE (K,M) modes, precomputed quadratic coupling tensors (`intrinsic-modal-nonlinear-rom`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Nonlinear ODE in intrinsic (velocity, strain) coordinates projected onto linear FE (K,M) modes — precomputed quadratic coupling tensors

## Cases

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- Evidence: [feniax/intrinsic/dq_common.py · contraction_gamma1 / contraction_gamma2 (einsum 'ijk,jk->i')](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dq_common.py), [feniax/intrinsic/couplings.py · Gamma1, Gamma2 coupling coefficient computation](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/couplings.py)
- Effect: claim: nonlinear analysis in time similar to or shorter than the linear Nastran solution; source: README.md; conditions: very-high-aspect-ratio aircraft example
- Use in training: Turn flexible aircraft dynamics into a quadratic ODE in a few hundred modal coordinates so an RL env step is a few einsums.
- Pitfalls: coupling tensors need memory cubic in mode count Nm (27M elements at 300 modes, inferred)
- Pitfalls: mode truncation accuracy checked against Nastran sol 400

```
res = jnp.einsum("ijk,jk->i", gamma1, jnp.tensordot(q1, q1, axes=0))
```

