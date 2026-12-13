# Secant/Steffensen acceleration of MultiApp Picard fixed-point iteration from the two previous iterates, then relaxation (`secant-steffensen-fixed-point-acceleration`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Accelerate MultiApp Picard fixed-point iteration with Secant/Steffensen using the previous two iterates, then relax

## Cases

### [idaholab/moose](../../analyses/idaholab__moose.md)

- Evidence: [framework/src/executioners/SecantSolve.C · SecantSolve](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/executioners/SecantSolve.C), [framework/src/executioners/SteffensenSolve.C · SteffensenSolve](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/executioners/SteffensenSolve.C)
- Use in training: Reduce fixed-point iterations between two coupled sims (e.g. aero-structure). Lightweight alternative to anderson-acceleration.
- Pitfalls: Steffensen must alternate even/odd iterations — changes the meaning of iteration count

