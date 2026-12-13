# Separate TP degree for MoE experts (ETP) decoupling attention TP from expert parallelism (`expert-tensor-parallel-decoupled`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: Give MoE experts a separate TP degree (ETP) to decouple attention TP from expert parallelism

## Cases

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- Evidence: [examples/deepseek_v3/README.md · DeepSeek-V3-to-mcore-tp8-pp8-etp1-ep16](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/deepseek_v3/README.md)
- Use in training: Split attention with TP8 while experts use ETP1/EP16 so expert GEMMs are not split, keeping efficiency.
- Pitfalls: ETP must also match when converting checkpoints (converter argument)

