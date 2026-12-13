# Store expensive results (code cell execution, Sass compile, notebook filters) with an input content hash; reuse on hash match (`content-hash-solve-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `wallclock-eval-cost`
- Repositories: 3

Also known as: JSON-cache each convergence-sweep solve keyed by problem content hash + parameters; silently regenerate on schema version mismatch or corruption / Pickle-cache results with the checksum of the input dict as the file name / Store the results of expensive computation (code-cell execution, Sass compilation, notebook filters) with an input-content hash and use the stored copy without recomputation if the hash is equal - line endings normalized to LF before hashing to match across OSes

## Cases

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- Evidence: [smt/utils/caching.py · cached_operation](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/utils/caching.py)
- Use in training: Cache expensive preprocessing and training results of the same config by input hash to skip reruns.
- Pitfalls: The pickle format risks cross-version incompatibility

```
checksum = _caching_checksum(inputs_dict)
filename = "%s/%s_%s.dat" % (data_dir, desc, checksum)
```

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [pterasoftware/_convergence_cache.py · SOLVE_CACHE_VERSION / solve_cache_key / load_solve_cache](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_convergence_cache.py)
- Use in training: Cache hyperparameter/mesh sweep results keyed by content hash to remove repeat-run cost.
- Pitfalls: Cache version must be bumped even for bug fixes that change values

```
# ... also when a fix changes the value a given key should
# map to, which would otherwise leave incorrect entries readable under their original keys.
SOLVE_CACHE_VERSION = 10
```

### [quarto-dev/quarto-cli](../../analyses/quarto-dev__quarto-cli.md)

- Evidence: [src/command/render/freeze.ts · freezeExecuteResult / defrostExecuteResult / freezeInputHash](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/command/render/freeze.ts), [src/core/sass/cache.ts · SassCache.getFromHash / getOrSet](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/sass/cache.ts), [src/core/jupyter/filtered-notebook-cache.ts · filteredNotebookFromCache (notebookInvalidation)](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/jupyter/filtered-notebook-cache.ts)
- Use in training: Key data-preprocessing outputs (tokenization, normalization, feature extraction) by a hash of source and settings and reuse them for the same input - hash after normalizing line endings and serialization
- Pitfalls: The hash looks only at input file contents - frozen results are used as is even if external data or package versions change (inferred - the code hashes only input files)
- Pitfalls: SassCache validates the key and hash format (32-char md5) and invalidates on mismatch

```
// use frozen version for force or equivalent source hash
if (force || hash === freezeInputHash(source)) {
...
return md5HashSync(format(readTextFileSync(input), LF));
```

