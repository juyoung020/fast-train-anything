# 특수 토큰 바이트 구간을 기록해 두고 그 사이 평문 구간을 added vocab 없는 토크나이저로 encode_batch_fast 병렬 인코딩 (`segment-parallel-tokenization`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: 특수 토큰 바이트 구간을 기록해 두고 그 사이 평문 구간을 added vocab 없는 토크나이저로 encode_batch_fast 병렬 인코딩, 특수 토큰은 ID 직접 삽입

## 사례

### [deepseek-ai/deepseek-recipe](../../analyses/deepseek-ai__deepseek-recipe.md)

- 근거: [deepseek-recipe-encoding/src/tokenizer.rs · PromptTokenizer::encode_ids](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe-encoding/src/tokenizer.rs)
- 학습에 쓰는 법: 긴 문맥 데이터 토큰화를 구간 병렬로 — 특수 토큰 주입도 막힘.

```
let encodings = self.plain_tokenizer.encode_batch_fast(regions, false)
for range in special_ranges { ids.extend_from_slice(encoding.get_ids()); ids.push(self.special_token_id(...)?); }
```

