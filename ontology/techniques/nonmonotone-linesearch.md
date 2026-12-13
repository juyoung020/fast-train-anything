# Non-monotone Armijo line search against a moving average + filter line search (`nonmonotone-linesearch`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Non-monotone Armijo line search on a moving-average criterion + filter line search

## Cases

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [include/aligator/core/linesearch-nonmonotone.hpp · NonmonotoneLinesearch](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/linesearch-nonmonotone.hpp), [include/aligator/core/filter.txx · FilterTpl::run](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/filter.txx)
- Use in training: Not requiring strict monotone decrease on noisy objectives means fewer clipped steps and faster convergence

```
mov_avg = avg_eta * avg_weight * mov_avg + phi0;
avg_weight = avg_eta * avg_weight + 1;  mov_avg /= avg_weight;
phia <= mov_avg + options_.armijo_c1 * a_opt * dphi0;
```

