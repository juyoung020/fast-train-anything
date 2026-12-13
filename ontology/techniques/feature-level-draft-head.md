# Draft with a one-layer head extrapolating next features from target-model hidden features (+ previous token embedding), no separate draft model (`feature-level-draft-head`)

- Category: `speculative-decoding`
- Bottleneck: `latency-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Generate drafts with a 1-layer head that extrapolates the next feature from the target model's hidden features (+ previous-token embedding) without a separate draft model, sharing the target model's lm_head and embedding

## Cases

### [SafeAILab/EAGLE](../../analyses/SafeAILab__EAGLE.md)

- Evidence: [eagle/model/cnets.py · Model.forward, Model.topK_genrate](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py)
- Effect: claim: EAGLE-1 13B 3x vs ordinary decoding, 1.6x vs Medusa; source: README.md; conditions: 2x RTX 3090, fp16, Vicuna 13B
- Use in training: In RL with large rollout-generation latency, use a lightweight head trained on the policy's hidden features as the draft (the head must be updated whenever the policy is updated)
- Pitfalls: If the draft vocabulary is reduced (draft_vocab_size), it must be mapped back to target vocabulary ids through the d2t mapping

