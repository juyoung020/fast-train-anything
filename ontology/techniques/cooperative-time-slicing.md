# Yield to the event loop every 10 ms in the hot loop (`cooperative-time-slicing`)

- Category: `cpu-parallel`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: Yield to the event loop every 10 ms in a hot loop

## Cases

### [radarsimx/radarsimapp](../../analyses/radarsimx__radarsimapp.md)

- Evidence: [dsp.ts · makeYielder](https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/dsp.ts)
- Use in training: To keep responsiveness while doing long post-processing (FFT, etc.) in a single-threaded runtime.

