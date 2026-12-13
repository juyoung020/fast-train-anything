# Eliminate gas species variables analytically to shrink the Newton linear system below species count (`reduced-element-space-newton`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Analytically eliminate gas-species variables to shrink the Newton linear system from the species count (hundreds to 2000+) to the element plus active condensed-phase count (a few to a dozen), reusing preallocated matrix buffers in place

## Cases

### [nasa/cea](../../analyses/nasa__cea.md)

- Evidence: [source/equilibrium.f90 · EqSolver_assemble_matrix](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/equilibrium.f90 · EqSolver_solve](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90)
- Use in training: In multi-species chemical-reaction and thermodynamic-equilibrium simulations or CFD-coupled combustion models, solve the equilibrium composition at O(N_elem^3) instead of O(N_species^3).
- Pitfalls: A change of the condensed-phase active set or the vanishing of a trace element can make the reduced matrix singular, so the element reduction and restoration logic in correct_singular is essential

```
G => soln%G(:num_eqn, :num_eqn+1)
do i = 1, ne
    tmp = nj_linear * A_g(:, i)
    do j = 1, ne
        G(r, c) = dot_product(tmp, A_g(:, j))
```

