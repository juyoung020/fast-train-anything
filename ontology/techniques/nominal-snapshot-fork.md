# Staged runs: run the nominal scenario once, saving model copies at each fault injection time (ctimes) (`nominal-snapshot-fork`)

- Category: `warm-start-continuation`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Staged execution - run the nominal scenario once while saving a model copy at each fault-injection time (ctimes), and start each fault scenario from the copy at its time instead of t=0

## Cases

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- Evidence: [src/fmdtools/sim/propagate.py · MultiEventSimulation.run_nom (ctimes = samp.get_times()) / MultiEventSimulation.gen_inputs (self.mdls[scen.time].copy())](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py), [src/fmdtools/sim/propagate.py · Simulation (SimEvent(copy=True))](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py)
- Use in training: In RL environments, run a common prefix segment (e.g., takeoff and initial maneuvers) once, snapshot the state at that point and start several branch episodes from there - removing repeated prefix simulation
- Pitfalls: Memory use is saved-copy count x model size (pre-checked with check_mdl_memory)
- Pitfalls: For models with random state (Rand), the copy-time state must equal the nominal for the same meaning (inferred)
- Pitfalls: With a pool, copies are pickled to workers, incurring serialization cost (copy=not bool(self.pool))

```
if with_copy:
    kwar['ctimes'] = self.samp.get_times()
...
return [({**sim_kwar, 'scen': scen, 'mdl': self.mdls[scen.time].copy()},
         call_kwar) for scen in scenlist]
```

