# More warm-up microbatches in interleaved 1F1B to overlap EP all-to-all with compute, and wgrad split to overlap PP communication (`ep-overlap-more-warmup-microbatches`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Increase the warm-up microbatch count of interleaved 1F1B to overlap EP all-to-all with compute, and split wgrad to overlap PP communication

## Cases

### [ref/moonshot](../../analyses/ref__moonshot.md)

- Evidence: [https://arxiv.org/abs/2507.20534 · EP overlap](https://arxiv.org/abs/2507.20534)
- Use in training: Fix existing 1F1B to hide EP communication without DualPipe.
- Pitfalls: More warm-up means more activation memory - paired with the FP8 storage above

