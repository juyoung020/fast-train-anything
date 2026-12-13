# ref/openai

- URL: https://openai.com/index/techniques-for-training-large-neural-networks/
- commit: `0`
- relevance: partial

## Overview

OpenAI 'Techniques for training large neural networks': an overview of parallelism and memory techniques (almost no numbers). Code-side contributions are in the triton and tiktoken records.

## Techniques

### activation-compression — compressing stored activations (Gist), compressing gradients before synchronization (DALL·E)

- Category `memory-saving`, Bottleneck activation-memory, communication
- Evidence: [https://openai.com/index/techniques-for-training-large-neural-networks/ · Compression](https://openai.com/index/techniques-for-training-large-neural-networks/)
- Use in training: a compression candidate when memory and communication are the bottleneck.

