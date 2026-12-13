# Provide matrix-free partials for OpenMDAO components via JAX jvp/vjp (compute_jacvec_product) (`jax-jvp-vjp-in-mdo-component`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `developer-time`
- Repositories: 1

Also known as: Provide OpenMDAO components' matrix-free partials through JAX jvp/vjp (compute_jacvec_product)

## Cases

### [UIUC-ESDL/SPI2py](../../analyses/UIUC-ESDL__SPI2py.md)

- Evidence: [src/SPI2py/API/projection.py · ProjectMDBDComponent.compute_jacvec_product](https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/API/projection.py)
- Use in training: For components with large outputs (grid density), provide only JVP/VJP without Jacobian assembly
- Pitfalls: jnp.array conversion on every call and np.asarray return cause host-device round trips

