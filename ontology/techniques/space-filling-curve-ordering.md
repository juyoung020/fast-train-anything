# Sort, store and partition elements by space-filling-curve linear id (`space-filling-curve-ordering`)

- Category: `memory-layout`
- Bottleneck: `communication`, `load-imbalance`, `uncoalesced-access`
- Repositories: 1

## Cases

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- Evidence: [src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx · element_get_linear_id](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx), [README.md · Pluggable space-filling curves (SFCs)](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/README.md)
- Use in training: Sort large entity sets (particles, agents) in Morton order to improve neighbor search, cache locality and GPU partitioning
- Pitfalls: Making the SFC swappable costs virtual dispatch; the generic implementation is slower than bit-op-specific ones (estimate)

```
while (ancestor.level != 0) {
  const t8_child_id childid = element_get_child_id (&ancestor);
  element_get_parent (&ancestor, &ancestor);
  for (int ichild = 0; ichild < childid; ichild++) { ... parent_id += num_child_descendants; }
  id += parent_id;
}
```

