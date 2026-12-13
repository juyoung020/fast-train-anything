# Bisect the graph by cumulative weight size into two models, with fp32 casts and output checks at the boundary (`weight-size-bisect-chunking`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Split the graph in half by cumulative weight size into two models, with fp32 casts and output checks at the boundary

## Cases

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- Evidence: [python_coreml_stable_diffusion/chunk_mlprogram.py · _get_op_idx_split_location / _verify_output_correctness_of_chunks](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/chunk_mlprogram.py)
- Use in training: Models exceeding device memory are split by weight size and loaded sequentially
- Pitfalls: After splitting, check via PSNR that the chained output of both chunks matches the original model

```
half_size = total_size_in_mb / 2
if (cumulative_size_in_mb > half_size and not op.op_type.startswith("const") ...
```

