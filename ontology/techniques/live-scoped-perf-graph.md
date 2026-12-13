# Scoped timer graph + print long-running sections (over 5 s) live during execution (`live-scoped-perf-graph`)

- Category: `measurement`
- Bottleneck: `developer-time`
- Repositories: 1

## Cases

### [idaholab/moose](../../analyses/idaholab__moose.md)

- Evidence: [framework/src/utils/PerfGraph.C · PerfGraph::PerfGraph (_live_print_time_limit)](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/utils/PerfGraph.C)
- Use in training: Aggregate per-stage time of long training/sim runs hierarchically and flag seemingly stalled sections while running.

