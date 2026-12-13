# Least-squares fit results across input sizes to O(1)/O(N)/O(NlogN)/O(N^2)/O(N^3) and report RMS (`complexity-fit-bigo`)

- Category: `diagnose`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Least-squares fit results over multiple input sizes to O(1)/O(N)/O(NlogN)/O(N^2)/O(N^3) and report RMS

## Cases

### [google/benchmark](../../analyses/google__benchmark.md)

- Evidence: [src/complexity.cc · MinimalLeastSq, FittingCurve](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/complexity.cc)
- Use in training: Check the polynomial order of env step time growth with entity count or horizon length (finds e.g. N^2 collision checks)
- Pitfalls: Slopes change at cache hierarchy boundaries (L1→L2→DRAM), skewing a single BigO fit

