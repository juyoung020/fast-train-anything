# Disk-cache surrogate training data with pickle (`offline-artifact-disk-cache`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

## Cases

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py · initialize](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py)
- Use in training: Cache tables/surrogates on disk but invalidate with a hash key of inputs (geometry, grid, code version)
- Pitfalls: File name is only the vehicle tag, so stale cache is reused when geometry changes — needs a content-hash key

```
with open(self.filename, 'rb') as file:
    self.training = pickle.load(file)
print("\n Aerodynamic training data loaded. Delete the file and rerun to regenerate.")
```

