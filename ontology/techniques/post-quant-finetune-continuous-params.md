# Finetune continuous params beyond frozen codes (sign vectors, scales, norms) layerwise then end-to-end to correct inter-layer effects (`post-quant-finetune-continuous-params`)

- Category: `quantization`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Fine-tune the continuous parameters not fixed by quantized codes (sign vectors, scales, norms) layer-wise then end-to-end to correct inter-layer interactions

## Cases

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- Evidence: [lib/algo/finetune.py · finetune](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py), [quantize_llama/finetune_e2e_llama.py · main](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/finetune_e2e_llama.py)
- Use in training: For low-bit policies, freeze discrete codes and refit only a few continuous parameters with a distillation loss
- Pitfalls: Disabling with --ft_epochs 0 reproduces earlier QuIP# results

