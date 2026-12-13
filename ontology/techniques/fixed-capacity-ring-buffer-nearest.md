# Fixed-capacity ring buffer + binary search on monotonic timestamps (no allocation), toArray cached by dirty flag (`fixed-capacity-ring-buffer-nearest`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `postprocessing-cost`
- Repositories: 1

Also known as: Fixed-capacity ring buffer + binary search on monotonic timestamps (no allocation); toArray cached via a dirty flag

## Cases

### [altnautica/ADOSMissionControlGCS](../../analyses/altnautica__ADOSMissionControlGCS.md)

- Evidence: [src/lib/ring-buffer.ts · RingBuffer.nearest / RingBuffer.push](https://github.com/altnautica/ADOSMissionControlGCS/blob/8b8d195d105855973dbb8b7c679132732628a5f5/src/lib/ring-buffer.ts)
- Use in training: Keep training logs and observation history in a fixed-capacity circular buffer and answer time queries without copies.
- Pitfalls: Assumes monotonic timestamps - binary search results are wrong if broken

```
* Binary search over the logical order, which is valid because pushes are
* monotonic in time for every buffer in the telemetry store. Allocates
* nothing: `toArray()` would copy the whole buffer per lookup, and these
* are read on the frame path.
```

