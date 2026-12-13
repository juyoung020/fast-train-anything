# When grammar state uniquely determines the next string, append without model decode; roll back boundary tokens by retokenization (`jump-forward-decoding`)

- Category: `speculative-decoding`
- Bottleneck: `latency-bound`, `postprocessing-cost`
- Repositories: 1

Also known as: If the grammar state uniquely determines the next string, append it without a model decode, with boundary tokens rolled back by re-tokenization

## Cases

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- Evidence: [cpp/serve/engine_actions/batch_jumpforward.cc · BatchJumpForwardActionObj (FindJumpForwardString, RetokenizeWithNewString)](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/batch_jumpforward.cc)
- Use in training: In agent RL rollouts producing JSON or function-call formatted actions, fill format-forced tokens without a model call
- Pitfalls: The last token, which is a prefix of another token, is rolled back at the next decode and blurs the distribution, so it is left out when appending (comment)
- Pitfalls: Not applied when logprob is requested

```
auto jump_forward_str = mstate->grammar_matcher->FindJumpForwardString();
...
RetokenizeWithNewString(mstate, jump_forward_str, MAX_ROLLBACK_TOKENS_);
// Commit new tokens (kv cache is handled in the next decode)
```

