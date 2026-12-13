# Convert DAVE-ML aero data and equations to Python modules (tables via ndsplines interpolation) (`daveml-to-code`)

- Category: `codegen`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Convert DAVE-ML aerodynamic data and equations to a Python module (tables interpolated with ndsplines)

## Cases

### [nasa/simupy-flight](../../analyses/nasa__simupy-flight.md)

- Evidence: [simupy_flight/parse_daveml.py · ProcessDaveML / ndsplines.make_interp_spline](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/parse_daveml.py)
- Use in training: Auto-generate tables and equations from a standard aerodynamic model file so the fast training implementation and the reference implementation come from the same source

