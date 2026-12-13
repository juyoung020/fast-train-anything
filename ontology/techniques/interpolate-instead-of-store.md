# Do not store the third sequence (x); reconstruct it by lerp of y and z so memory matches the base optimizer (`interpolate-instead-of-store`)

- Category: `memory-saving`
- Bottleneck: `optimizer-state-memory`
- Repositories: 1

Also known as: Don't store the third sequence (x); reconstruct it round-trip via lerp of y and z so memory matches the base optimizer

## Cases

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- Evidence: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.eval](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py), [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.train](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- Use in training: Reinterpret a single parameter buffer via mode switch to hold averaged weights without an extra buffer.
- Pitfalls: Floating-point round-trip error — the Reference version uses more memory but is numerically stable (recommended for research)
- Pitfalls: Code using fp16 cached parameters (part of GradScaler) must refresh the cache manually

```
# eval:  p.lerp_(end=state['z'], weight=1-1/beta1)
# train: p.lerp_(end=state['z'], weight=1-beta1)
```

