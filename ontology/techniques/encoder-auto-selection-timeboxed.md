# Try candidate encodings within a time cap and auto-select the best encoder (`encoder-auto-selection-timeboxed`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Trial candidate encodings within a time limit and auto-select the best encoder

## Cases

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- Evidence: [adsg_core/optimization/assign_enc/selector.py · EncoderSelector._get_best_assignment_manager](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py), [adsg_core/optimization/assign_enc/time_limiter.py · run_timeout](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/time_limiter.py)
- Use in training: Cut RL design-choice cost by scoring observation/action encoding candidates (discrete action factorization, hierarchical actions) by imputation ratio and information index within a short time limit and auto-selecting.
- Pitfalls: Kills threads by injecting KeyboardInterrupt via PyThreadState_SetAsyncExc, so it does not stop immediately inside C extensions
- Pitfalls: Incompatible with gevent monkeypatched environments (code raises RuntimeError explicitly)

```
encoding_timeout = .25  # sec
n_mat_max_eager = 1e3
assignment_manager = run_timeout(self.encoding_timeout, _instantiate_manager, encoder)
except (TimeoutError, MemoryError): continue
if imputation_ratio == 1. and distance_correlation >= .95: break
```

