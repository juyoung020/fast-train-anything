# Generate Python source (for loop + linear_indices.append) for index template constraints once, exec it, reuse for all indices (`template-source-codegen-exec`)

- Category: `codegen`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Generate and exec Python source once for an indexed template constraint (for loop + linear_indices.append) and reuse it for all indices

## Cases

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- Evidence: [pyomo/repn/linear_template.py · LinearTemplateRepn._build_evaluator / _build_evaluator_fcn / compile](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/linear_template.py), [pyomo/core/expr/template_expr.py · template expression](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/core/expr/template_expr.py)
- Use in training: Evaluate repeated structure (the same expression per entity) in bulk with once-generated code instead of per-entity tree traversal (the Python version of original -> generated kernel)
- Pitfalls: Bake coefficients in with repr if constant, otherwise to_string - an equivalence check between generated code and the original expression is needed

```
ans.append(indent + f'linear_indices.append({k})')
ans.append(indent + f'linear_data.append({coef})')
exec(fcn, env)
```

