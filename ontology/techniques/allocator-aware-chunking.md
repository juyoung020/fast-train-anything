# Trace in 65536-ray chunks so arrays stay under the OS allocation threshold (about 1 MB VirtualAlloc on Windows) (`allocator-aware-chunking`)

- Category: `cache-blocking`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Split the trace into units of 65536 rays so arrays do not exceed the OS allocation threshold (about 1 MB VirtualAlloc on Windows)

## Cases

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/surfaces/_chunked_trace.py · trace_in_parts (_CHUNK_SIZE, _MIN_RAYS, _ENABLED)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_chunked_trace.py)
- Effect: claim: About 3x for tracing 1 million rays (Windows); source: docs/developers_guide/performance_internals.rst; conditions: Disabled on Linux where it is 1.4-1.6x slower
- Use in training: In NumPy-based CPU sims, process in pieces below the allocator threshold instead of huge temporary arrays
- Pitfalls: The effect is opposite per platform - measure and enable per platform
- Pitfalls: Decisions across all rays (Newton tolerance floor, whether absorbed) are reported per piece and if they differ the whole thing is re-traced

```
# Each new array of that size then pays a page fault for each page.
```

