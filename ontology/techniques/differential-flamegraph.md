# Differential flame graph merging before/after folded stacks to color increases/decreases (normalized by total samples) (`differential-flamegraph`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Differential flame graph merging before/after folded stacks and coloring increases/decreases (normalized by total samples)

## Cases

### [brendangregg/FlameGraph](../../analyses/brendangregg__FlameGraph.md)

- Evidence: [difffolded.pl · normalize (-n)](https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/difffolded.pl)
- Use in training: Compare training-step profiles before/after optimization to see which functions shrank or newly appeared
- Pitfalls: Vanished stacks do not appear in a graph based on one side's widths, so draw both directions (--negate)
- Pitfalls: Different sample counts require -n normalization

```
# USAGE: ./difffolded.pl [-hns] folded1 folded2 | ./flamegraph.pl > diff2.svg
# diff1.svg: widths show the before profile, colored by what WILL happen
# diff2.svg: widths show the after profile, colored by what DID happen
```

