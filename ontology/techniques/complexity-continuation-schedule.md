# Continuation schedule fixing then gradually doubling mesh complexity per stage (`complexity-continuation-schedule`)

- Category: `warm-start-continuation`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: A continuation schedule that holds mesh complexity fixed per stage then transitions gradually (2x)

## Cases

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- Evidence: [pyrefine/controller/smooth_transition.py · ControllerSmoothTransition.compute_complexity](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/smooth_transition.py)
- Use in training: Raise sim-resolution and difficulty curricula with fixed intervals + gradual transitions rather than steps to prevent training collapse.
- Pitfalls: Jumping 2x in one cycle moves the shock position and destabilizes the solver -> eased with a 4-stage transition (docstring)

```
self.steps_per_complexity = 5
self.complexity_multiplier = 2.0
self.steps_per_transition = 4
complexity = self.initial_complexity * self.complexity_multiplier**(exponent)
```

