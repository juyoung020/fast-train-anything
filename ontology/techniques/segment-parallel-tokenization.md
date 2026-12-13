# Record special-token byte spans and encode plain-text spans in between in parallel with encode_batch_fast using a tokenizer without added vocab (`segment-parallel-tokenization`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`
- Repositories: 1

Also known as: Record special-token byte spans, encode the plain-text spans between them in parallel with encode_batch_fast using a tokenizer without added vocab, and insert special token IDs directly

## Cases

### [deepseek-ai/deepseek-recipe](../../analyses/deepseek-ai__deepseek-recipe.md)

- Evidence: [deepseek-recipe-encoding/src/tokenizer.rs · PromptTokenizer::encode_ids](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe-encoding/src/tokenizer.rs)
- Use in training: Tokenize long-context data in parallel spans; also blocks special token injection.

```
let encodings = self.plain_tokenizer.encode_batch_fast(regions, false)
for range in special_ranges { ids.extend_from_slice(encoding.get_ids()); ids.push(self.special_token_id(...)?); }
```

