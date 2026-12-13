# Build the weight sync plan between differently sharded training and inference once at init, verify, reuse every iteration (`planned-cross-sharding-param-sync`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 1

Also known as: Build the weight-sync plan between differently sharded training and inference once at init, validate it, reuse every iteration

## Cases

### [alibaba/ChatLearn](../../analyses/alibaba__ChatLearn.md)

- Evidence: [chatlearn/synchronizer/parameter_sync.py · MCoreParameterSyncGroup.initialize / sync](https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/chatlearn/synchronizer/parameter_sync.py), [chatlearn/synchronizer/mappers/megatron_llm_mapper.py · Megatron->vLLM name/shard mapping](https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/chatlearn/synchronizer/mappers/megatron_llm_mapper.py)
- Effect: claim: 137% improvement over prior at 70B+70B (whole system); source: README.md; conditions: N+N config
- Use in training: Removes mapping and comm-group computation from per-iteration RL weight sync, leaving only communication.
- Pitfalls: Comment notes there is no way to validate the plan before actual communication (only partially via validate_sync_mapping)

```
planner = get_planner_cls(self.src_model, self.dst_model)(...)
self.plan = planner.make_plan(self.src_model, self.dst_model)
planner.setup_synchronizer(self.src_model, self.dst_model, self.plan)
```

