# Selective backprop: backprop only the top keep (0.5) fraction of examples by forward loss, only during 50-90% of training (`loss-based-selective-backprop`)

- Category: `training-loop`
- Bottleneck: `compute-bound`, `sample-efficiency`
- Repositories: 1

Also known as: Selective backprop - backprop only the examples in the top keep (0.5) fraction by forward loss, only during 50-90% of training

## Cases

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- Evidence: [composer/algorithms/selective_backprop/selective_backprop.py · select_using_loss](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/selective_backprop/selective_backprop.py)
- Use in training: Skip backprop for easy samples.
- Pitfalls: The selection forward pass costs extra - make it cheap by shrinking the input with scale_factor

