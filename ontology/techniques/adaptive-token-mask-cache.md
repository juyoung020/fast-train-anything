# At grammar compile time precompute context-independent accepted/rejected tokens per parser state (store smaller side or bitset); at decode check only context-dependent uncertain tokens (`adaptive-token-mask-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `gpu-idle`, `postprocessing-cost`, `preprocessing-cost`
- Repositories: 1

Also known as: At grammar compile time, precompute per parser state the accept and reject tokens that are context-independent (store only the smaller side or a bitset), and at decode check only the context-dependent 'uncertain' tokens

## Cases

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- Evidence: [cpp/compiled_grammar_impl.h · AdaptiveTokenMask (StoreType kAccepted, kRejected, kAcceptedBitset)](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/cpp/compiled_grammar_impl.h)
- Use in training: In agent RL rollouts producing format-constrained actions (JSON tool calls), precompute mask computation to cut CPU waiting between GPU decode steps (also applies to action masks in general - precomputing the valid action set per state)
- Pitfalls: The index is the sorted-vocabulary order (sorted_decoded_vocab), not the token id - conversion needed when building the mask
- Pitfalls: Compile cost is high, so per-grammar caching (reusing the compiled grammar) is assumed

```
// Accepted: tokens that can be determined by the current ParserState to be acceptable
// Rejected: tokens that can be determined by the current ParserState to be unacceptable
// Uncertain: tokens that need the state of the parent ParserStates to determine if acceptable
enum class StoreType { kAccepted = 0, kRejected = 1, kAcceptedBitset = 2 };
```

