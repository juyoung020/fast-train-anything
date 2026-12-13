# Block-size-weighted approximate minimum degree (AMD) elimination order on the block graph; quotient graph avoids explicit fill (`approximate-minimum-degree-ordering`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Block-size-weighted approximate minimum degree (AMD) elimination order on the block graph, without explicitly forming fill through the quotient graph

## Cases

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- Evidence: [src/graph/elimination_order.cpp · approximate minimum degree (Amestoy-Davis-Duff 1996)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/graph/elimination_order.cpp), [src/graph/symbolic_factorization.cpp · symbolic factorization](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/graph/symbolic_factorization.cpp)
- Use in training: In inner optimizations with block-sparse Hessians such as SLAM, bundle adjustment and multibody systems, fix the elimination order first to minimize fill

```
// Approximate minimum degree (Amestoy, Davis, Duff, SIAM J. Matrix Anal. Appl.
// 17(4), 1996) on the block graph, with every degree weighted by block size.
// The elimination graph is kept as a quotient graph ... so fill is never formed explicitly.
```

