# Evolve several generations on a surrogate neural net, then evaluate for real once (NSGA-III ML) (`surrogate-inner-generations`)

- Category: `surrogate-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Evolve several generations first on a surrogate neural network and then do the real evaluation only once (NSGA-III ML)

## Cases

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- Evidence: [glennopt/optimizers/nsga3_ml.py · NSGA3_ML.optimize_from_population](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/optimizers/nsga3_ml.py), [glennopt/optimizers/nsga3_ml.py · NSGA3_ML.train](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/optimizers/nsga3_ml.py)
- Use in training: In expensive sim-based HPO and design search, run ml_evals generations in advance on the surrogate and do the real evaluation only once per generation.
- Pitfalls: The model is retrained from scratch every generation (retrain=False) - training cost grows as data grows
- Pitfalls: The MSE between surrogate predictions and real evaluations is recorded in history.csv to monitor surrogate trust

```
train_loss, test_loss = self.train(copy.deepcopy(all_individuals), False)
for _ in range(self.ml_evals): # perform nsga evaluations on the ML Model
    newIndividuals = self.__crossover_mutate__(individuals)
    newIndividuals = evaluation_func(newIndividuals,self.model,...)
    individuals,... = sort_and_select_population(newIndividuals,ref_points, self.pop_size)
self.evaluate_population(individuals,pop)
mse = compute_mse(individuals,newIndividuals)
```

