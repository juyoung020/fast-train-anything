# Accelerate scalar-heavy ops with scalar symbolic (SX) graphs (`scalar-expression-graph-sx`)

- Category: `jit-compilation`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Speed up scalar-heavy operations with scalar symbolic (SX) graphs

## Cases

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [docs/source/under-the-hood.md · Symbolic types: MX and SX](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/docs/source/under-the-hood.md), [src/archimedes/_core/_function/_compile.py · FunctionCacheBase.__init__ (kind)](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py)
- Use in training: Use SX for scalar-op-heavy functions such as the dynamics RHS, and MX for the outer layer that calls them (integration, estimation)
- Pitfalls: SX cannot hold interpolation, ODE or optimization nodes, and mixing SX/MX often errors

```
# SX produces scalar symbolic arrays ... can produce highly efficient code,
# but is limited to a subset of possible operations (no interpolation)
# MX ... embed interpolation, ODE solves, optimization solves ... may not be as fast as SX
@arc.compile(kind="SX")
```

