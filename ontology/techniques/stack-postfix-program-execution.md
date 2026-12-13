# Execute prefix tokens on a reversed stack for vectorized evaluation over all data (`stack-postfix-program-execution`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Execute prefix tokens with a reversed stack and evaluate vectorized over the whole data

## Cases

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- Evidence: [physo/physym/execute.py · ExecuteProgram](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/execute.py)
- Use in training: Evaluate symbolic candidates with torch vectorization on the data axis and keep only the token loop in Python.
- Pitfalls: Python loop per program (as many as tokens) - only the data axis is vectorized, the program axis is sequential

```
for i in range (start, -1, -1):
    ...
    args = curr_stack[-token.arity:][::-1]
    res = token.function(*args)
    curr_stack = curr_stack[:-token.arity]
    curr_stack.append(res)
```

