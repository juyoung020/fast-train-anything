# Stateless microkernels process only some output tiles (m_idx, n_idx); thread distribution and scheduling left to the calling runtime (`stateless-tile-ukernel-api`)

- Category: `cpu-parallel`
- Bottleneck: `developer-time`, `thread-oversubscription`
- Repositories: 1

Also known as: Stateless microkernels process only some output tiles (m_idx, n_idx) - thread distribution and scheduling left to the calling runtime

## Cases

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- Evidence: [README.md · flexibility to dispatch the operation among different working threads](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/README.md)
- Use in training: Plug directly into the framework's existing thread pool to avoid nesting with a library-internal pool (oversubscription)
- Pitfalls: Caller must align boundaries to multiples of mr/nr (KAI_ASSERT)

```
The API of the micro-kernel is intended to provide the flexibility to dispatch the operation
among different working threads or process only a section of the output tensor.
```

