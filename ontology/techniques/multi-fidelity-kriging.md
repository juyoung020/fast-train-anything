# Autoregressive multi-fidelity kriging (MFK) with many low-fidelity and few high-fidelity samples (`multi-fidelity-kriging`)

- Category: `surrogate-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Autoregressive multi-fidelity kriging (MFK) with many low-fidelity samples + a few high-fidelity samples

## Cases

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- Evidence: [smt/applications/mfk.py · MFK](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/applications/mfk.py), [smt/applications/mfkpls.py · MFKPLS](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/applications/mfkpls.py)
- Use in training: Build a surrogate by mixing many results from short training/coarse sims (low fidelity) with a few from long training (high fidelity).
- Pitfalls: No gain if correlation between fidelities is low

