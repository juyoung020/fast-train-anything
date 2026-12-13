# Asynchronous island model: independent evolution per island, migration along a topology (parallelism and diversity together) (`island-model-parallel-evolution`)

- Category: `cpu-parallel`
- Bottleneck: `communication`, `load-imbalance`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Asynchronous island model — each island evolves independently, migrating along a topology (parallelism and diversity at once) / Run multiple populations (islands) per core and periodically migrate only top individuals

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · populations=31, topn=12, fraction_replaced=0.00036, fraction_replaced_hof=0.0614](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py), [README.md · Assuming we have 4 cores, this means 2 populations per core, so one is always running.](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/README.md)
- Use in training: Structure population training like PBT/ES as multiple populations per core + rare migration to hide sync waits.
- Pitfalls: Keep 2+ populations per core so a core never idles while one waits on migration (README comment)

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- Evidence: [pygmo/_py_islands.py · mp_island.run_evolve / ipyparallel_island](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_islands.py), [pygmo/expose_topologies.cpp · topology bindings](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/expose_topologies.cpp)
- Use in training: Parallelize HPO, evolution strategies and PBT per island, periodically migrating top individuals (hyperparameters, policy weights) between islands.
- Pitfalls: use_pool=False spawns a new process per evolution (slow, but needed for migration studies).

