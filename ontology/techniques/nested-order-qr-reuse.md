# Factor the observation matrix by QR once; solve every order n with the leading block R[:n,:n] (`nested-order-qr-reuse`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Factor the observability matrix with one QR; solve every order n from the leading block R[:n,:n]

## Cases

### [dagghe/pyOMA2](../../analyses/dagghe__pyOMA2.md)

- Evidence: [src/pyoma2/functions/ssi.py · SSI_fast](https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py), [src/pyoma2/functions/ssi.py · SSI (baseline - pinv per order)](https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py)
- Use in training: In system identification sweeping model order/hidden size (preprocessing for surrogate dynamics learning), factor once and reuse leading blocks so the order sweep costs a single O(n^3).
- Pitfalls: R[:n,:n] is upper triangular, so solve_triangular instead of inv is cheaper and more stable (estimate)

```
Q, R = np.linalg.qr(Oup)
S = np.dot(Q.T, Odw)
for n in trange(0, ordmax + 1, step):
    A.append(np.dot(np.linalg.inv(R[:n, :n]), S[:n, :n]))
```

