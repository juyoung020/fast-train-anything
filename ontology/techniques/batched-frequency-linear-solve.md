# Whole frequency axis via einsum cross-spectra + one batched np.linalg.solve (`batched-frequency-linear-solve`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: The whole frequency axis in one einsum cross-spectrum + one batched np.linalg.solve

## Cases

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- Evidence: [src/sdynpy/signal_processing/sdynpy_frf.py · timedata2frf](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/signal_processing/sdynpy_frf.py), [src/sdynpy/core/sdynpy_shape.py · ShapeArray.compute_frf (einsum 'mo,mi,fm->oif')](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_shape.py)
- Use in training: In data processing for system identification, remove Python loops with a batched solve instead of a frequency loop.
- Pitfalls: Memory spikes when the frequency x channel tensor grows

```
Gxf = np.einsum('...iaf,...jaf->...fij', response_ffts, np.conj(reference_ffts))
Gff = np.einsum('...iaf,...jaf->...fij', reference_ffts, np.conj(reference_ffts))
H = np.moveaxis(np.linalg.solve(np.moveaxis(Gff, -2, -1), np.moveaxis(Gxf, -2, -1)), -2, -1)
```

