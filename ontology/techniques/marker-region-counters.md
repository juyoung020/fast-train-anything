# Measure counters only in regions of interest via code markers (LIKWID_MARKER_START/STOP) (`marker-region-counters`)

- Category: `diagnose`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Measure counters only for the region of interest with code-region markers (LIKWID_MARKER_START/STOP)

## Cases

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- Evidence: [src/libperfctr.c · likwid_markerStartRegion, likwid_markerStopRegion](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/src/libperfctr.c)
- Use in training: Wrap only the env-step region of the training loop and look at the counters
- Pitfalls: If the region is too short, the counter-read cost dominates

