# Extract code blocks from docs (skill references) via AST and regression-test them with CPU fakes (`doc-snippet-regression-test`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Extract code blocks from docs (skill references) via AST and regression-test with CPU fakes

## Cases

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- Evidence: [tests/optimize-for-gpu/test_documented_algorithms.py · documented_function](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/tests/optimize-for-gpu/test_documented_algorithms.py)
- Use in training: Run example code in skills/docs in CI so it does not rot
- Pitfalls: does not verify actual CUDA execution (stated in comments)

```
for block in re.findall(r"```python\n(.*?)```", source, re.S):
    tree = ast.parse(textwrap.dedent(block))
```

