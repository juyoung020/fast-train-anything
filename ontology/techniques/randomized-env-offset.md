# Insert a random 0-4096-byte env var per run to average out stack alignment and memory layout bias (`randomized-env-offset`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Put a random 0-4096-byte environment variable into every run to average out stack-alignment and memory-layout bias

## Cases

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- Evidence: [src/util/randomized_environment_offset.rs · value](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/util/randomized_environment_offset.rs)
- Use in training: Accept CPU micro-optimizations (a few percent gain) only as an average over several layout randomizations
- Pitfalls: Just changing environment size or link order can make a difference of several percent, so a single-layout comparison is an illusion

```
/// [1] Mytkowicz, 2009. Producing Wrong Data Without Doing Anything Obviously Wrong!
pub fn value() -> String { "X".repeat(rand::random_range(0..4096)) }
```

