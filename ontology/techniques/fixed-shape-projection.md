# Apply the kernel to the whole grid so array shapes stay fixed as objects move (differentiable projection without topology change) (`fixed-shape-projection`)

- Category: `jit-compilation`
- Bottleneck: `recompilation`
- Repositories: 1

Also known as: Apply the kernel over the whole grid so array shapes stay fixed even when objects move (differentiable projection without topology change)

## Cases

### [UIUC-ESDL/SPI2py](../../analyses/UIUC-ESDL__SPI2py.md)

- Evidence: [src/SPI2py/models/projection/projection.py · project_component](https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/projection/projection.py)
- Use in training: Avoid jit recompilation with a fixed-size broadcast instead of a neighbor list that changes with entity positions
- Pitfalls: More compute than evaluating only the active region (traded for fixed shape)

```
# Apply the kernel to all grid elements. This keeps projection shapes fixed
# as objects translate and rotate, which is friendlier to JAX/OpenMDAO.
```

