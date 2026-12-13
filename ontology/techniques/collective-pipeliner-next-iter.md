# In a layer while-loop push collectives to the next iteration to overlap with all of the next layer's compute (loop peeling) (`collective-pipeliner-next-iter`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: In a layer-iteration while loop, push the collective to the next iteration to overlap with the whole next-layer computation (loop peeling)

## Cases

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/hlo/transforms/collectives/collective_pipeliner.h · CollectivePipeliner](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/collectives/collective_pipeliner.h)
- Use in training: In scan-stacked transformer layers, hide reduce-scatter/all-gather behind the next layer's computation
- Pitfalls: One iteration is peeled outside the loop, so code size and one more buffer are needed

```
// while (i < LAYERS, x_prev, y_prev) {
//   xg = all-reduce(x_prev)
//   yg = all-reduce(y_prev)
//   x = computation(p0)
//   y = computation(p1)
//   x_prev = x
```

