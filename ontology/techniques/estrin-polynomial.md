# Evaluate high-degree polynomials with Estrin's scheme (power-of-two subtrees) instead of Horner to shorten FMA dependency chains (`estrin-polynomial`)

- Category: `precision`
- Bottleneck: `latency-bound`
- Repositories: 1

Also known as: Evaluate high-degree polynomials with Estrin (power-of-2 subtrees) instead of Horner to shorten FMA dependency chains

## Cases

### [google/highway](../../analyses/google__highway.md)

- Evidence: [hwy/contrib/math/math-inl.h · Estrin](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/math/math-inl.h)
- Use in training: Switch polynomial approximations (exp/tanh) in activation/reward functions to Estrin to halve latency chains
- Pitfalls: Rounding error distribution differs from Horner so ULP must be revalidated

```
// Estrin's Scheme is a faster method for evaluating large polynomials on
// super scalar architectures. It works by factoring the Horner's Method
// polynomial into power of two sub-trees that can be evaluated in parallel.
```

