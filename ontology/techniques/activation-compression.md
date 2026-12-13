# Compress stored activations (Gist), compress gradients before sync (DALL-E) (`activation-compression`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `communication`
- Repositories: 1

Also known as: Compress stored activations (Gist), compress gradients before synchronization (DALL-E)

## Cases

### [ref/openai](../../analyses/ref__openai-training-large-nn.md)

- Evidence: [https://openai.com/index/techniques-for-training-large-neural-networks/ · Compression](https://openai.com/index/techniques-for-training-large-neural-networks/)
- Use in training: Compression candidates when memory and communication are the bottleneck.

