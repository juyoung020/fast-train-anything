# Reserve a large virtual address range, map physical memory on demand to grow (`virtual-memory-reserve-grow`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `memory-roundtrip`
- Repositories: 1

Also known as: Reserve a large virtual address range and map physical memory only as needed to grow

## Cases

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/device/state.cpp · resizeArchetype (alloc->mapMemory(grow_base, ...))](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/state.cpp)
- Use in training: Grow buffers without realloc+copy in environments with varying entity counts (stable pointers)
- Pitfalls: Exceeding the reservation cap (reservedRows) asserts - the cap must be designed

```
void *grow_base = (char *)column_base + cur_mapped_bytes;
alloc->mapMemory(grow_base, mapped_bytes_diff);
```

