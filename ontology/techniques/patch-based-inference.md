# Run memory-heavy early stages per spatial patch (overlap by receptive field, recompute) (`patch-based-inference`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-capacity`
- Repositories: 1

Also known as: Run the memory-hungry early stages per spatial patch (recomputing the overlap of the receptive field)

## Cases

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- Evidence: [code_generator/PatchBasedUtil.py · getPatchParams / get_recompute_layer](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/PatchBasedUtil.py)
- Effect: claim: MobileNetV2 peak memory reduced 8x; source: README.md; conditions: patch-based stage applied up to the split point (split_idx)
- Use in training: If activation memory in the front of a high-resolution observation encoder is the bottleneck, stream spatial tiles all the way through
- Pitfalls: Computation is duplicated by the receptive-field overlap at patch boundaries - choose the split point and patch count by peak memory and compute together

```
grain_size = out_shape // n_patch
patch_params["single_rf"] = compute_receptive_field(layers, patch_params["layer_cnt"], 1)
patch_params["grain_rf"] = compute_receptive_field(layers, patch_params["layer_cnt"], grain_size)
patch_params["pad_l"] = patch_params["single_rf"] // 2
```

