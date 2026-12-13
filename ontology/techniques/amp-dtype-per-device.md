# Low-precision LayerNorm: disable autocast, cast input to bf16/fp16 and run LayerNorm (same throughput as fused kernel) (`amp-dtype-per-device`)

- Category: `precision`
- Bottleneck: `correctness-risk`, `memory-bandwidth`
- Repositories: 2

Also known as: Low-precision LayerNorm - turn off autocast and lower the input to bf16/fp16 to run LayerNorm (same throughput as the fused kernel) / fp16+GradScaler on CUDA, bf16 (no scaler) on CPU, off on MPS

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_neural/trainer/trainer.py · amp_settings](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/trainer.py)
- Use in training: Decide the mixed-precision dtype per device in one place so the same config runs on every device.
- Pitfalls: MPS autocast was excluded because silent per-operator fallbacks make measurements non-reproducible

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- Evidence: [composer/algorithms/low_precision_layernorm/low_precision_layernorm.py · LPLayerNorm](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/low_precision_layernorm/low_precision_layernorm.py)
- Use in training: Run normalization in low precision where autocast would upcast it to fp32.
- Pitfalls: Rare loss spikes

