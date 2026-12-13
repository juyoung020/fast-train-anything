# Direction from Shampoo, magnitude (norm) grafted from Adam/SGD update (`learning-rate-grafting`)

- Category: `optimizer-design`
- Bottleneck: `developer-time`, `sample-efficiency`
- Repositories: 1

Also known as: Direction from Shampoo, magnitude (norm) grafted from the Adam/SGD update

## Cases

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/README.md · Features: Learning rate grafting](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/README.md), [distributed_shampoo/preconditioner/adagrad_preconditioner_list.py · AdagradPreconditionerList](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/adagrad_preconditioner_list.py)
- Use in training: Keep the existing Adam lr schedule and get only the Shampoo direction — minimal hyperparameter re-search.
- Pitfalls: Grafting only on second moments, first moment separate. Eigenvalue-corrected variant (SOAP) usually needs no grafting

