# Demote atomics on addresses uniquely accessed by the loop index to load-add-store (`demote-loop-unique-atomics`)

- Category: `kernel-structure`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: Demote atomic operations on addresses accessed uniquely by the loop index to load-add-store

## Cases

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/transforms/demote_atomics.cpp · DemoteAtomics](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/demote_atomics.cpp)
- Use in training: Let the compiler turn an atomic += the user habitually writes into a plain operation only when safe
- Pitfalls: If the uniqueness analysis is wrong it is a race bug - the analysis depends on loop_unique marks and SNode access flags

```
// $d' = load $a ; $e' = add $d' $b ; store [$a <- $e']   <-- added by demote_atomic
```

