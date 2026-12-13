# Coarse-to-fine beam search making one schedule decision at a time, partial states scored by a small neural cost model (loop-nest stats as features), random dropout for diversity (`learned-cost-model-beam-search`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Coarse-to-fine beam search making schedule decisions one at a time, scoring each partial state with a small neural cost model (features = loop nest stats), diversified via random dropout

## Cases

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/autoschedulers/adams2019/AutoSchedule.cpp · optimal_schedule_pass / random_dropout](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/AutoSchedule.cpp), [src/autoschedulers/adams2019/DefaultCostModel.cpp · DefaultCostModel](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/DefaultCostModel.cpp), [src/autoschedulers/adams2019/retrain_cost_model.cpp · main](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/retrain_cost_model.cpp)
- Use in training: Framework for filtering schedule candidates by prediction alone without measurement (compile time limits)
- Pitfalls: Cost model must be retrained on target hardware measurements (retrain_cost_model) to be accurate

```
// A single pass of coarse-to-fine beam search.
int progress = s->num_decisions_made * params.beam_size + expanded;
internal_error << "Ran out of legal states with beam size " << params.beam_size << "\n";
```

