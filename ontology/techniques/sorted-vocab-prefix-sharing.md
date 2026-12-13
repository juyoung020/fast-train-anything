# Sort vocabulary lexicographically; keep parser state for the longest common prefix (LCP) with the previous token and only roll back and rematch the rest (`sorted-vocab-prefix-sharing`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `preprocessing-cost`
- Repositories: 1

Also known as: Sort the vocabulary lexicographically, keep the parser state up to the longest common prefix (LCP) with the previous token, and roll back and re-match only the differing part

## Cases

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- Evidence: [cpp/grammar_compiler.cc · uncertain token loop (lcp_len, PopLastStates)](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/cpp/grammar_compiler.cc)
- Use in training: When checking many string candidates with the same automaton, cut cost by the common prefix through sorting + LCP reuse

```
// Many tokens may contain the same prefix, so we will avoid unnecessary matching
// by finding the longest common prefix with the previous token.
if (lcp_len > prev_matched_size) {        // Case 1. prefix already rejected -> reject
} else if (lcp_len < prev_matched_size) { // Case 2. rollback
    PopLastStates(prev_matched_size - lcp_len);
```

