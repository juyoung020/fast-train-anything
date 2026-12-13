# Exact analyzer and fast approximate analyzer, chosen by size (`fast-vs-complete-analyzer`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Two analyzers, exact and fast approximate (chosen by size)

## Cases

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- Evidence: [adsg_core/optimization/hierarchy/fast.py · FastHierarchyAnalyzer](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/hierarchy/fast.py), [adsg_core/optimization/hierarchy/complete.py · SelChoiceEncHierarchyAnalyzer](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/hierarchy/complete.py)
- Use in training: For env analysis (e.g. counting valid actions) also split into an exact version for small problems and an upper-bound approximation for large ones.
- Pitfalls: The fast version only gives combination counts as a Cartesian product upper bound and omits some info

```
Hierarchy analyzer that ignores most of the choice interactions and thereby
cannot provide some information, however should work quickly for any design space size.
# Cartesian product as upper bound
```

