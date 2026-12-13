# Declare the constant sparse defect Jacobian as the Kronecker product of differentiation matrix D and state-size identity (`sparse-partials-kron`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Declare the defect sparse Jacobian as a constant via the Kronecker product of the differentiation matrix D and an identity of the state size

## Cases

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- Evidence: [dymos/transcriptions/pseudospectral/components/radau_defect_comp.py · sp.kron(sp.csr_matrix(self._D), sp.eye(size), format='coo')](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/transcriptions/pseudospectral/components/radau_defect_comp.py)
- Use in training: Declare derivatives of linear and constant blocks once by structure and do not recompute them every iteration.
- Pitfalls: Constant partials are set once in setup with val= - not rewritten in compute_partials.

```
sparse_D_of_size = sp.kron(sp.csr_matrix(self._D), sp.eye(size), format='coo')
r, c = sparse_D_of_size.nonzero()
self.declare_partials(of=var_names['rate_defect'], wrt=..., rows=r, cols=c, val=sparse_D_of_size.data)
```

