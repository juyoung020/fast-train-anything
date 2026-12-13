# Separate per-line Python vs native time using the fact that timer signals are deferred during native calls (`signal-deferral-python-native-split`)

- Category: `diagnose`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Separate per-line Python/native time using the property that timer signals are delayed during native calls

## Cases

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- Evidence: [scalene/scalene_cpu_profiler.py · python_time and c_time computation](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/scalene/scalene_cpu_profiler.py)
- Use in training: Use the per-line 'Python % vs native %' to tell lines already fast via numpy/torch calls from pure-Python loop lines and select vectorization targets
- Pitfalls: If the signal happens to arrive during Python execution, the C time written earlier is counted as 0 -> corrected by the CALL instruction position

```
# python_time ≈ last_cpu_interval, c_time = the excess CPU time by which the signal was deferred
python_time = last_cpu_interval
c_time = max(elapsed.virtual - python_time, 0)
# wall-clock mode: if right after a CALL instruction, count it all as native
```

