# Force numpy or pure-Python array backend via env var and test both (`dual-backend-env-switch`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Force numpy or pure-Python array backend via env var to test both

## Cases

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [src/gradient_free_optimizers/_array_backend/__init__.py · GFO_ARRAY_BACKEND](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_array_backend/__init__.py)
- Use in training: Allow forcing the fast path (GPU/native) and the reference path via env var so CI runs both, and make downgrades an error in production.
- Pitfalls: Needs a pinning option that turns silent downgrades (falling back to the slow path when the fast backend is missing) into errors

```
Set ``GFO_ARRAY_BACKEND=pure`` to exercise the pure Python backend even when
NumPy is installed. ... ``GFO_ARRAY_BACKEND=numpy`` pins the NumPy backend and turns a missing NumPy
into an error instead of a silent downgrade.
```

