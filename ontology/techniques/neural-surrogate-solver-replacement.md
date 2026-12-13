# Replace an expensive viscous panel solver (XFOIL) with a pure NumPy MLP surrogate (NeuralFoil) + Mahalanobis confidence gate (`neural-surrogate-solver-replacement`)

- Category: `model-reduction`
- Bottleneck: `iteration-count`, `tail-latency`, `wallclock-eval-cost`
- Repositories: 3

Also known as: Replace the expensive viscous panel solver (XFOIL) with a pure NumPy MLP surrogate (NeuralFoil) + Mahalanobis confidence gate / Replace the high-cost solver (xfoil) with a trained neural surrogate (neuralfoil) for optimization evaluation / Replace the iterative solve (XFoil viscous-inviscid coupling) with a small MLP, result guaranteed and C-infinity continuous

## Cases

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- Evidence: [airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py · get_aero_from_kulfan_parameters](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py), [airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py · _squared_mahalanobis_distance](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py), [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator._build_data_set](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py)
- Effect: claim: T1 polar ~10 ms, T2 polar ~100 ms vs XFOIL 1-5 s; source: README.md; conditions: 8+8 CST-Kulfan parameters, pure NumPy inference, includes 2 evaluations (normal/flipped) for symmetry
- Use in training: In early RL/shape-optimization exploration, replace expensive physics solvers with a light MLP surrogate, also computing OOD confidence via Mahalanobis distance in input latent space as the high-fidelity fallback criterion.
- Pitfalls: Out-of-distribution (OOD) inputs mix in unphysical cl/cd unless the Mahalanobis-distance confidence filter (MIN_CONFIDENCE=0.5) drops low-confidence points
- Pitfalls: Fitting 8 CST weights can slightly blur leading-edge curvature, so precise design near stall (cl_max) needs XFOIL reference validation

```
y = net(x)
y[:, 0] = y[:, 0] - _squared_mahalanobis_distance(x) / (2 * _scaled_input_distribution["N_inputs"])
```

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- Evidence: [neuralfoil/main.py · get_aero_from_kulfan_parameters.net (w @ x + b, swish)](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py), [README.md · Speed table](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/README.md)
- Effect: claim: About 30x single and about 1000x batch at the same accuracy; source: README.md; conditions: CPU, XFoil resolution and NF model size varied together
- Use in training: Replacing the expensive aerodynamic and contact iterative solves of an RL environment with a learned MLP removes non-convergence and enables batch vectorization.
- Pitfalls: Errors on out-of-distribution shapes - monitor with analysis_confidence
- Pitfalls: Larger models have more output 'wobble', which can hurt gradient-based optimization (README)

```
def net(x):
    while len(layer_indices_to_iterate) != 0:
        i = layer_indices_to_iterate.pop(0)
        x = nn_params[f"net.{i}.weight"] @ x + np.reshape(nn_params[f"net.{i}.bias"], (-1, 1))
        if len(layer_indices_to_iterate) != 0:
            x = np.swish(x)
```

### [sandialabs/oso-airfoils](../../analyses/sandialabs__oso-airfoils.md)

- Evidence: [runfiles/neuralfoil_wrapper_noprint.py · run (import neuralfoil as nf)](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/neuralfoil_wrapper_noprint.py), [runfiles/README.md · run_nf_*.json vs run_*.json](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/README.md)
- Effect: claim: neuralfoil takes 24-48 hours on a laptop, xfoil needs 128+ cores; source: runfiles/README.md; conditions: N_k=8, N_pop=200
- Use in training: Search in RL and design optimization by swapping the slow sim for a trained surrogate, and confirm only the final candidates with the original sim.
- Pitfalls: Surrogate optima need re-verification at high fidelity (inferred)

