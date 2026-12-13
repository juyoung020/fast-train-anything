# Turn 64 bytes into 64-bit masks with vector compares (eq('"'), eq('\\')), classify structural chars and whitespace via a 16-entry low-nibble table (/ 0x20 trick) (`simd-bitmask-classification`)

- Category: `simd-intrinsics`
- Bottleneck: `branch-divergence`, `preprocessing-cost`
- Repositories: 1

Also known as: Turn 64 bytes into 64-bit masks by vector comparison (eq('"'), eq('\\')), and classify structural characters and whitespace by a lower-nibble 16-entry table lookup (| 0x20 trick)

## Cases

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- Evidence: [src/haswell.cpp · json_character_block::classify](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/haswell.cpp), [src/generic/stage1/json_string_scanner.h · json_string_scanner::next](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/generic/stage1/json_string_scanner.h)
- Use in training: In text, log and CSV preprocessing, replace per-byte branches with mask operations
- Pitfalls: Because of | 0x20, control characters 0C/1A are also mistaken for , and : -> rechecked in stage 2 (comment)

```
// If you use | 0x20 to turn [ and ] into { and }, the lower 4 bits of each character is unique.
// We exploit this, using a simd 4-bit lookup to tell us which character match against
const auto whitespace_table = simd8<uint8_t>::repeat_16(' ', 100, 100, 100, 17, 100, 113, 2, 100, '\t', '\n', 112, 100, '\r', 100, 100);
```

