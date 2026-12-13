# Two objectives: lexicographic sort, then sweep the running min of the second objective to assign fronts (`biobjective-sorted-sweep`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: For 2 objectives, assign fronts by lexicographic sorting followed by a sweep of the second objective's minimum

## Cases

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/functions/standard/non_dominated_sorting.py · _fast_biobjective_nondominated_sort](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/standard/non_dominated_sorting.py)
- Use in training: With only 2 objectives, use a sort-based sweep instead of the general O(MN^2) sort.
- Pitfalls: Ties in the first objective must be in ascending order of the second (comment)
- Pitfalls: Inferred: the docs say O(N log N) but it rescans everything per front, giving O(N·K) in the front count K
- Pitfalls: Inferred: two exactly identical points are assigned to different fronts by the >= comparison

```
sorted_indices = np.lexsort((F[:, 1], F[:, 0]))
...
if sorted_F[i, 1] >= min_second_obj:
    is_dominated = True
```

