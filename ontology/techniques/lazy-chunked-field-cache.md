# Compute and cache 3D field chunks only on first access (bitset) (`lazy-chunked-field-cache`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Compute and cache the 3D field in chunks only when first queried (bitset)

## Cases

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- Evidence: [core/include/openballistics/interpolators/lazy_trilinear.hpp · lazy_trilinear<Value, ChunkBits=4>::evaluate / get_or_create_chunk (std::bitset evaluated)](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/interpolators/lazy_trilinear.hpp)
- Use in training: Gridding and caching expensive wind-field or terrain functions only where the trajectory passes gives interpolation speed without precomputing a global table.
- Pitfalls: unordered_map chunk lookup/creation is inside evaluate, so mutable state in a const method - not thread safe (inferred)

