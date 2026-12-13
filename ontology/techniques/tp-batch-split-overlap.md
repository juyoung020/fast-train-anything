# Domino: split the batch into independent pieces, overlapping one piece's TP communication with another's compute (`tp-batch-split-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Domino - split the batch into independent pieces and overlap one piece's TP communication with another's compute

## Cases

### [ref/microsoft](../../analyses/ref__microsoft-zeropp-ulysses-domino.md)

- Evidence: [https://arxiv.org/abs/2409.15241 · Domino](https://arxiv.org/abs/2409.15241)
- Effect: claim: Up to 1.3x vs Megatron-LM; source: https://arxiv.org/abs/2409.15241; conditions: DGX-H100
- Use in training: Hide TP communication.

