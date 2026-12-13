# In distillation sample only 256 teacher logits per token by teacher probability (`sparse-teacher-logit-distillation`)

- Category: `training-loop`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: In distillation, sample only 256 teacher logits per token by teacher probability

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2503.19786 · Section 2.2 Distillation](https://arxiv.org/abs/2503.19786)
- Use in training: Cut distillation storage and transfer cost for large-vocabulary models

