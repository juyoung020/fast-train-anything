# Delegate non-dominated sorting and hypervolume to a C library (moocore), own code only outside its limits (`delegate-to-native-library`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Delegate non-dominated sorting and hypervolume to the C library (moocore), implementing only the out-of-limit cases itself

## Cases

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/util/nds/non_dominated_sorting.py · NonDominatedSorting.do](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/util/nds/non_dominated_sorting.py), [pymoo/indicators/hv/__init__.py · from moocore import hypervolume](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/indicators/hv/__init__.py)
- Use in training: In multi-objective HPO and league evaluation, use verified native libraries for Pareto ranking and HV instead of writing your own.
- Pitfalls: With a user-defined dominator the native path cannot be used

```
# moocore's native functions support at most 255 objectives (the range of its
# C dimension type); beyond that pymoo falls back to its own implementation
elif self.dominator is None and F.shape[1] <= MOOCORE_MAX_OBJECTIVES:
    ranks = pareto_rank(F_sort)
```

