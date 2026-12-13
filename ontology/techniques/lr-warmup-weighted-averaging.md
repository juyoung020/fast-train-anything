# Weight averaging by (k+1)^r · lr_max^p, reducing early warm-up iterations' contribution (`lr-warmup-weighted-averaging`)

- Category: `convergence-control`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Weight the average by (k+1)^r · lr_max^p — lowers the contribution of early warmup iterates

## Cases

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- Evidence: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.step (weight_lr_power)](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- Use in training: When combining warmup with iterate averaging, keep bad early iterates from dragging down the final average.
- Pitfalls: v1.3 changed weight decay behavior during warmup — old behavior is AdamWScheduleFreePaper

