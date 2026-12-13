# jeffhammond/STREAM

## Overview
A mirror of McCalpin STREAM. Copy (a=b), Scale (a=q·b), Add (a=b+c), Triad (a=b+q·c), OpenMP.

## Techniques
- `sustained-bandwidth-ceiling`: arrays ≥ 4x cache, best time excluding the first of NTIMES=10 iterations, bytes counted as 2/2/3/3 arrays (RFO not included, so real traffic is larger), OFFSET avoids power-of-two conflicts, `checkSTREAMresults` validation.
- `numa-interleave-bandwidth`: first touch in parallel initialization.

## Use in training
The denominator of CPU-side bandwidth efficiency = STREAM Triad.

## Sources
- https://github.com/jeffhammond/STREAM/blob/6703f7504a38a8da96b353cadafa64d3c2d7a2d3/stream.c
