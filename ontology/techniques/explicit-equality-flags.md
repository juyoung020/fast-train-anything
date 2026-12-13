# Pass per-constraint equality flags to the solver to aid structure detection (`explicit-equality-flags`)

- Category: `problem-structure`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Pass a per-constraint equality flag list to the solver to aid structure detection

## Cases

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- Evidence: [fatrop_nlpsol.py · options["equality"] = equality](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py)
- Use in training: When assembling a low-level NLP directly, pass the equality/inequality split so the solver recognizes dynamics continuity constraints as stage boundaries.
- Pitfalls: The Opti interface infers it automatically, but the low-level nlpsol path must pass it explicitly

