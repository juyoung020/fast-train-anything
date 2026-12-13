# Top-down decomposition of pipeline slots into Frontend, Bad Speculation, Backend (Memory/Core), Retiring; drill down the bottleneck branch (`topdown-microarch-analysis`)

- Category: `diagnose`
- Bottleneck: `branch-divergence`, `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Hierarchically decompose pipeline slots into Frontend, Bad Speculation, Backend (Memory/Core), Retiring and descend the bottleneck branch

## Cases

### [andikleen/pmu-tools](../../analyses/andikleen__pmu-tools.md)

- Evidence: [spr_server_ratios.py · Frontend_Bound, Bad_Speculation, Backend_Bound, Memory_Bound, DRAM_Bound, Core_Bound, Ports_Utilization, Retiring](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/spr_server_ratios.py), [toplev.py · --drilldown, --only-bottleneck](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py)
- Use in training: When a CPU env sim is slow - Memory_Bound->DRAM_Bound means data layout (SoA, compression), Core_Bound->Ports means dependency chains/vectorization, Bad_Speculation means remove branches
- Pitfalls: Ratio files differ per CPU generation (separate for SPR, ICX, ADL P/E cores); on hybrid CPUs avoid migrating across core types
- Pitfalls: Each node has a threshold (e.g. Backend > 0.2); only branches exceeding it are highlighted as 'bottleneck'

```
class Backend_Bound:
    level = 1; domain = "Slots"; sample = ['TOPDOWN.BACKEND_BOUND_SLOTS']
    def compute(self, EV):
        self.val = (EV("PERF_METRICS.BACKEND_BOUND", 1) / EV("TOPDOWN.SLOTS", 1)) / PERF_METRICS_SUM(self, EV, 1) \
            if topdown_use_fixed else EV("TOPDOWN.BACKEND_BOUND_SLOTS", 1) / SLOTS(self, EV, 1)
        self.thresh = (self.val > 0.2)
```

