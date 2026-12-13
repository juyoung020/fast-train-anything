# LISA: every few steps enable requires_grad on n random layers only, limiting optimizer state and gradient memory to those layers (`lisa-random-layer-activation`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `optimizer-state-memory`
- Repositories: 1

Also known as: LISA - turn on requires_grad for only n random layers every fixed number of steps to limit optimizer-state and gradient memory of full-parameter training to a few layers

## Cases

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- Evidence: [swift/callbacks/lisa.py · LISACallback.switch_active_layers](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/lisa.py)
- Use in training: To approximate full-parameter fine-tuning at LoRA-level memory
- Pitfalls: If the optimizer is built over all parameters the state memory does not actually shrink - generating state for active layers only is assumed
- Pitfalls: Convergence differs depending on whether the previous layers' moments are dropped or kept when layers change

```
self.freeze_all_layers()
self.active_layers_indices = np.random.choice(range(self.total_layers), self.n_layers, replace=False)
for idx in self.active_layers_indices:
    for param in layers[idx].parameters():
        param.requires_grad = True
```

