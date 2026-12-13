# Fixed-size element memory pool (`object-memory-pool`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

## Cases

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- Evidence: [src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx · sc_mempool_new (element_size)](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx)
- Use in training: Reuse a pool instead of malloc when creating/deleting entities in hot loops

