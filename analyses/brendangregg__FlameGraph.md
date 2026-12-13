# brendangregg/FlameGraph

## Overview
A tool that folds sample stacks into the "folded" format (`f1;f2;f3 count`) (`stackcollapse-*.pl`) and draws them as SVG (`flamegraph.pl`). Effectively the industry-standard interchange format.

## Techniques
- `folded-stack-aggregation`: name-sorted merging, `--minwidth` omits small frames, `--flamechart` is chronological and unmerged, `--inverted` icicle, stackcollapse-perf `--inline` (addr2line), `--kernel` and `--jit` annotations.
- `differential-flamegraph`: `difffolded.pl -n before after | flamegraph.pl`: width is after, color is increase (red)/decrease (blue). The opposite direction (`--negate`) is also drawn to check vanished stacks.

## Verification
test.sh compares test/ perf samples → expected output in test/results.

## Anti-patterns
Misreading the x-axis as time. Broken stacks in builds without frame pointers.

## Sources
- https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/flamegraph.pl
- https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/difffolded.pl
- https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/stackcollapse-perf.pl
