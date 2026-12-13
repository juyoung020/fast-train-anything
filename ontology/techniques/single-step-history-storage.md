# Drop intermediate SMC generation records, keep only the last generation in memory (`single-step-history-storage`)

- Category: `postprocessing-reduction`
- Bottleneck: `memory-capacity`, `postprocessing-cost`
- Repositories: 1

Also known as: Discard SMC intermediate-generation records and keep only the last generation in memory

## Cases

### [nasa/pysips](../../analyses/nasa__pysips.md)

- Evidence: [pysips/sampler.py · _SingleStepStorage.save_step](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py)
- Use in training: In population-based training such as evolution, SMC and replay, carry only the last needed state and keep only scalars (phi, etc.) in the history to prevent memory growth.
- Pitfalls: Intermediate populations are discarded, so use the PickleStorage checkpoint path if diagnostics or resume are needed

```
def save_step(self, step):
    self._step_list = [step]
    self._phi_sequence.append(step.attrs["phi"])
```

