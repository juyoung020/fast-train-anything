# Progressive resolution: start at 0.5x size, last 20% at full size (multiple of 4) (`progressive-input-resizing`)

- Category: `scheduling-batching`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Progressive resizing - start at 0.5x size and use the original size for the last 20% (multiple of 4)

## Cases

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- Evidence: [composer/algorithms/progressive_resizing/progressive_resizing.py · ProgressiveResizing](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/progressive_resizing/progressive_resizing.py)
- Use in training: Cut early-phase cost when training on vision and observation images.

