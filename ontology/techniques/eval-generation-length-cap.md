# Cap eval generation length at min(max_length, max_new_tokens) (`eval-generation-length-cap`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`, `tail-latency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Cap eval generation length at the smaller of max_length and max_new_tokens

## Cases

### [huggingface/peft](../../analyses/huggingface__peft.md)

- Evidence: [method_comparison/MetaMathQA/README.md · Runtime performance (get_generation_config)](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/method_comparison/MetaMathQA/README.md)
- Effect: claim: A few very long generations tripled+ validation time; capping lost no accuracy; source: method_comparison/MetaMathQA/README.md; conditions: MetaMathQA
- Use in training: Cut eval-loop tail latency (a few long generations) to preserve training iteration speed

