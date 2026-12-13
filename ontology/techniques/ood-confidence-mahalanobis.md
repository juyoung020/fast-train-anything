# Calibrate output confidence by Mahalanobis distance to the training input distribution (`ood-confidence-mahalanobis`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Calibrate the confidence output with the Mahalanobis distance of the training input distribution

## Cases

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- Evidence: [neuralfoil/main.py · _squared_mahalanobis_distance / y[:, 0] - mahalanobis correction -> sigmoid (analysis_confidence)](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py)
- Use in training: When using a learned surrogate sim in RL, filter out-of-distribution states by confidence to prevent reward hacking (inferred).

