# Robust termination observing changes in x, f, and constraint violation over a period (`sliding-window-termination`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Robust termination that observes changes in x, f and constraint violation over a period

## Cases

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/termination/default.py · DefaultSingleObjectiveTermination / DefaultMultiObjectiveTermination](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/termination/default.py)
- Use in training: Judge training early stopping too by the change over a period window, not a single stall.

```
x = RobustTermination(DesignSpaceTermination(xtol), period=period)
f = RobustTermination(SingleObjectiveSpaceTermination(ftol, only_feas=True), period=period)
return max(p)   # the most advanced of several criteria
```

