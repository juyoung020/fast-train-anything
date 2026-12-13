# Batched evaluation path without instance state mutation (fast_evaluate) to remove object update overhead (`batched-stateless-evaluate`)

- Category: `vectorization`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Batch evaluation path that does not mutate instance state (fast_evaluate), removing object-update overhead

## Cases

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- Evidence: [Web/coolprop/SVDSBTL.rst · fast_evaluate (batched, no instance mutation)](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/SVDSBTL.rst)
- Use in training: Make property/table lookups pure functions over entity arrays for easy vectorization and GPU porting

