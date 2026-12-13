# Formally prove sampler and attribution logic in Lean and check against extracted code (`formally-verified-profiler-core`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Formally prove the sampler and attribution logic in Lean and compare with the extracted code

## Cases

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- Evidence: [formal/lean/Scalene/MemorySampler.lean · interval > 0 assumption](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/formal/lean/Scalene/MemorySampler.lean), [formal/extract/scalene_verified_core.py · extracted verified core](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/formal/extract/scalene_verified_core.py)
- Use in training: Measurement tools can be wrong too, so pin the core computations (attribution, sampling) with property tests

