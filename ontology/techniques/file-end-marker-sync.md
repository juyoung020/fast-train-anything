# Judge files written by external programs complete only when size is stable and an end marker is present (`file-end-marker-sync`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Decide completion of files written by an external program by both stable size and an end marker

## Cases

### [LeonardoAVONI/WingLoop](../../analyses/LeonardoAVONI__WingLoop.md)

- Evidence: [WingLoop_Library/Aswing_Director.py · send_writefile_command_and_receive, _ends_with](https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/WingLoop_Library/Aswing_Director.py)
- Use in training: When collecting from external sims in parallel, confirm output completion with an explicit marker to prevent silent data corruption
- Pitfalls: Checking only stable size reads truncated files under parallel load, causing sample loss and duplication

```
# Under CPU load (parallel ASWING runs) a write can pause longer than the size-check interval,
# and the size test alone then returns a truncated file (seen 2026-11-01: spurious "not converged"
# steps and lost/duplicated samples after WingLoop's retry).
```

