# Pad axes when M/N/K are not tensor-core multiples to use tensor cores (TC_OPT=2), PADTO 32 in BEAM (`pad-strides-to-alignment`)

- Category: `memory-layout`
- Bottleneck: `tensor-core-underuse`, `uncoalesced-access`
- Repositories: 2

Also known as: If M/N/K are not multiples of the tensor-core size, pad the axes to apply tensor cores (TC_OPT=2), with a PADTO 32 action in BEAM / Pad tensor strides and matmul dimensions to multiples of 128 bytes and tensor-core sizes

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/config.py · shape_padding / comprehensive_padding / padding_alignment_bytes](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- Use in training: Aligning observation dims and hidden widths to multiples of 8/16/64 takes the tensor-core path without padding copies
- Pitfalls: Off by default on CPU (disable_padding_cpu) - only wastes cache capacity

```
# Pad input tensors of matmul/bmm/addmm to leverage Tensor Cores in NVIDIA GPUs
shape_padding = os.environ.get("TORCHINDUCTOR_SHAPE_PADDING", "1") == "1"
# CUDA max memory transaction size is 128 bytes for a warp.
padding_alignment_bytes = 128
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- Evidence: [tinygrad/codegen/opt/heuristic.py · hand_coded_optimizations (TC_OPT docstring)](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/heuristic.py), [tinygrad/codegen/opt/search.py · actions (BEAM_PADTO)](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py)
- Use in training: If the policy-network width is awkward, secure the tensor-core path by padding

```
2: allows kernels with M, N, K axes that are not multiples of the tensor core dimensions by applying padding those axes as needed
```

