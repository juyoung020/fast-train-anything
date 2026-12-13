# Keep parameter EMA in CPU memory, update asynchronously after each step (zero GPU memory and time) (`ema-on-cpu-async`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Keep the parameter EMA in CPU memory and update it asynchronously after the step - zero GPU memory and time

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2412.19437 · 3.2.3 Exponential Moving Average in CPU](https://arxiv.org/abs/2412.19437)
- Use in training: Take the evaluation EMA copy off the GPU.

