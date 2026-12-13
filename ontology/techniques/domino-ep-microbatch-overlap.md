# Feed several same-shape microbatches into one MoE layer call and alternate them stage by stage (`domino-ep-microbatch-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 1

Also known as: Feed several same-shape micro-batches into one MoE layer call and alternate stages (attn/gate→pre-dispatch→dispatch→expert→combine) to hide one batch's EP dispatch/combine comms behind another batch's expert compute

## Cases

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- Evidence: [xtuner/v1/module/decoder_layer/moe_decoder_layer.py · MoEDecoderLayer._micro_batch_forward](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/decoder_layer/moe_decoder_layer.py), [xtuner/v1/module/dispatcher/deepep.py · DeepEP dispatch/combine (EventOverlap, async_finish)](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/dispatcher/deepep.py)
- Use in training: Remove GPU idle in MoE training with heavy EP communication (intra-layer reduced version of DeepSeek DualPipe)
- Pitfalls: micro-batches must share shape to keep the compiled dynamic-token contract
- Pitfalls: forward events (forward_previous_event) and backward completion events must be passed as pairs to keep overlap in backward — passing only one is blocked with an internal error
- Pitfalls: activation memory for all micro-batches lives at once

```
Passing lists runs several equal-shaped micro-batches in one layer invocation (domino EP),
so that the expert dispatch/combine communication of one micro-batch overlaps the expert
compute of another.
...
dispatched = self.dispatcher.dispatch(pre_dispatched=pre_dispatched, topk_weights=..., async_op=True)
```

