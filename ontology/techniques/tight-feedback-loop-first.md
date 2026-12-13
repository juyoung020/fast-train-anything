# Before fixing, first build one fast, deterministic command that catches the failure (`tight-feedback-loop-first`)

- Category: `diagnose`
- Bottleneck: `developer-time`, `measurement-error`
- Repositories: 1

Also known as: Before fixing, first build a single command that is fast, deterministic and able to catch the failure

## Cases

### [mattpocock/skills](../../analyses/mattpocock__skills.md)

- Evidence: [skills/engineering/diagnosing-bugs/SKILL.md · Phase 1: Build a feedback loop](https://github.com/mattpocock/skills/blob/26fa27ad68141638ee4bc87a99b37dbca79a13da/skills/engineering/diagnosing-bugs/SKILL.md)
- Use in training: Training-speedup work too should first build a 'fixed-seed step benchmark + ground-truth comparison that finishes in seconds' command before optimizing, and find performance regressions by bisection after a baseline measurement (git bisect run).
- Pitfalls: The skill itself warns that a flaky 30-second loop is as good as none.

```
Can I make it faster? (Cache setup, skip unrelated init, narrow the test scope.)
Can I make it more deterministic? (Pin time, seed RNG, isolate filesystem, freeze network.)
Perf branch. ... establish a baseline measurement ... then bisect. Measure first, fix second.
```

