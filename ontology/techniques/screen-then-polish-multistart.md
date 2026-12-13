# Sample broadly, screen by cheap objective values only, gradient-descend only the top few (`screen-then-polish-multistart`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Sample widely -> screen with cheap objective values only -> gradient descent on just the top few

## Cases

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/optimizer/restart.py · Restart._setup](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/optimizer/restart.py)
- Use in training: In HPO, stage 1 filters many with short training (cheap evaluation) and stage 2 trains only a few for long.
- Pitfalls: Validation-based early stopping is meaningful only on a single monotone descent trajectory - mixing with multi-start makes patience misbehave (selection.py comment)

```
``Restart(LBFGS(), Sampling(64, LHS()), screen=8)``
f = np.asarray(self.problem.screen(cand), float)
cand = cand[np.argsort(f)[: self.screen]]
```

