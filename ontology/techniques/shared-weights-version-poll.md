# Poll only the shared-memory policy version number and copy weights only when it changes (`shared-weights-version-poll`)

- Category: `data-pipeline`
- Bottleneck: `host-sync`, `pcie-transfer`
- Repositories: 1

## Cases

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- Evidence: [sample_factory/algo/utils/model_sharing.py · ParameterClientGpu.ensure_weights_updated (latest_policy_version < server_policy_version)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/model_sharing.py)
- Use in training: Inference process decides whether to update by comparing a version integer instead of receiving weights every step
- Pitfalls: Warning on shared CUDA tensor shutdown (TODO in comments)

```
if self.latest_policy_version < server_policy_version and self._shared_model_weights is not None:
    self._actor_critic.load_state_dict(self._shared_model_weights)
```

