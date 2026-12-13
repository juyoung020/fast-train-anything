# Reformulate coupled induction-factor iteration as a 1-variable residual in inflow angle φ, bracket by quadrant, then Brent root find (guaranteed convergence) (`scalar-residual-bracketed-root`)

- Category: `algo-selection`
- Bottleneck: `branch-divergence`, `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Reformulate coupled induction-factor iteration as a single-variable residual in inflow angle phi; bracket quadrants in order and find the root with Brent (guaranteed convergence)

## Cases

### [byuflowlab/CCBlade.jl](../../analyses/byuflowlab__CCBlade.jl.md)

- Evidence: [src/CCBlade.jl · solve / firstbracket / residual_and_outputs](https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl)
- Effect: claim: Methodology is provably convergent; source: README.md; conditions: Based on Ning 2014 (we.1636) method
- Use in training: Replacing in-env prop/rotor aero models' fixed-point iteration (divergence, erratic iteration counts) with 1-variable bracketed root finding always converges and bounds iterations, good for batched execution
- Pitfalls: If no bracket is found, warns and returns zero loads — can retry with larger npts
- Pitfalls: Singularities at quadrant boundaries (+-pi/2) → epsilon offset

```
success, phiL, phiU = firstbracket(phi -> residual(phi, xv, pv), phimin, phimax, npts, backwardsearch)
function solve(x, p)
    phistar, _ = FLOWMath.brent(phi -> residual(phi, x, p), phiL, phiU)
    return phistar
end
```

