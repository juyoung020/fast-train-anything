# torch.compile per transformer layer instead of the whole model (reusing identical layers cuts compile time) (`per-layer-compile`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: torch.compile per transformer layer instead of the whole model (reusing identical layers shortens compile time)

## Cases

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- Evidence: [torchtune/training/_compile.py · compile_model](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_compile.py)
- Use in training: For policy networks and world models with repeated identical blocks, compile per block to cut startup delay
- Pitfalls: The first step is slow (warned in the log)

```
Utility to compile a transformer model inplace. On PyTorch nightlies we use per-layer compile
to reduce compile times. Otherwise we compile the full model, which takes longer.
m.compile(backend=backend)
```

