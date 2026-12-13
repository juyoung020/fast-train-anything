# clmul of the quote mask (carryless multiply by all ones) = prefix-xor marks in-string bits in one instruction; cross-block state via arithmetic shift (`carryless-prefix-xor`)

- Category: `divergence`
- Bottleneck: `branch-divergence`
- Repositories: 1

Also known as: Set the 'inside a string' bits in one instruction with clmul (carry-less multiplication of the quote mask by all ones) = prefix-xor, passing state between blocks by arithmetic shift

## Cases

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- Evidence: [include/simdjson/haswell/bitmask.h · prefix_xor](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/include/simdjson/haswell/bitmask.h), [include/simdjson/arm64/bitmask.h · prefix_xor (vmull_p64)](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/include/simdjson/arm64/bitmask.h)
- Use in training: Mark regions (inside brackets, quotes, etc.) with cumulative xor of bitmasks, branch-free

```
__m128i all_ones = _mm_set1_epi8('\xFF');
__m128i result = _mm_clmulepi64_si128(_mm_set_epi64x(0ULL, bitmask), all_ones, 0);
...
const uint64_t in_string = prefix_xor(quote) ^ prev_in_string;
prev_in_string = uint64_t(static_cast<int64_t>(in_string) >> 63);
```

