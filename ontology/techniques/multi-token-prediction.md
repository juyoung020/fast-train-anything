# Sequential MTP modules after the main model (depth D=1, shared embedding/output head) predict further tokens for denser training signal; reused as speculative decoding drafts (`multi-token-prediction`)

- Category: `optimizer-design`
- Bottleneck: `latency-bound`, `sample-efficiency`
- Repositories: 1

Also known as: Predict the next-next token too with a sequential MTP module after the main model (depth D=1, shared embedding and output head) to raise training-signal density, and reuse it at inference as the speculative-decoding draft

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2412.19437 · 2.2 Multi-Token Prediction](https://arxiv.org/abs/2412.19437)
- Effect: claim: Second-token acceptance rate 85-90%, TPS 1.8x; source: https://arxiv.org/abs/2412.19437; conditions: lambda=0.3 (10T) -> 0.1
- Use in training: Auxiliary multi-step-ahead prediction heads for sequence models (including policies) - more training signal, reused as the inference draft.
- Pitfalls: Lower the MTP loss weight late in training.

