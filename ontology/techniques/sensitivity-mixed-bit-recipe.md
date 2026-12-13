# Mixed-bit recipe: measure end-to-end PSNR per solo-compressed layer and pick the lowest bit width above threshold (`sensitivity-mixed-bit-recipe`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `memory-capacity`
- Repositories: 1

Also known as: Mixed-bit recipe measuring end-to-end PSNR when compressing each layer alone, choosing the lowest bit width above threshold

## Cases

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- Evidence: [python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py · build_recipe / benchmark_signal_integrity / descending_psnr_order](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py)
- Effect: claim: SDXL Unet 4.04-bit mixed palette; source: README.md; conditions: per public recipe
- Use in training: Automatically choose quantization bits for policy/value nets by per-layer sensitivity (action/value differences on the same inputs)
- Pitfalls: Sum of per-layer effects can differ from cumulative effect; recheck with the cumulative curve
- Pitfalls: PSNR must be measured with the same seed and prompt to be comparable

```
NBITS = [1, 2, 4, 6, 8]
for nbits in NBITS:
    avg_psnr = sum(results[str(nbits)][key])/len(RANDOM_TEST_DATA)
    if avg_psnr > psnr_threshold:
        achieved_nbits = nbits
        break
```

