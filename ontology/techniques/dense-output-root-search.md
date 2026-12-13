# 1D minimization (Brent) on dense-output interpolation without re-integration (`dense-output-root-search`)

- Category: `algo-selection`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: 1D minimization (Brent) over dense-output interpolation without re-integration

## Cases

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- Evidence: [core/include/openballistics/ballistics.hpp · optimize_time_of_flight_impl (brent_find_minima(interpolate(z,t)) inside the integrate_dense callback)](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/ballistics.hpp), [core/include/openballistics/math/minimizer.hpp · brent_find_minima](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/math/minimizer.hpp)
- Use in training: Get the closest-approach time (CPA) for reward and termination checks exactly by interpolation inside a step rather than at step boundaries.
- Pitfalls: The minimum interval is picked by miss-distance increase/decrease per step, so multiple minima within one step can be missed (inferred)

