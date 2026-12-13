# Hot start from a history file replaying previous run evaluations in order (`history-hotstart-replay`)

- Category: `warm-start-continuation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Hot start from a history file - replay the previous run's evaluations in order

## Cases

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- Evidence: [pyoptsparse/pyOpt_optimizer.py · _setHistory / _masterFunc (hotStart.pointExists(callCounter), x match checked with np.isclose)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py), [pyoptsparse/pyOpt_history.py · History](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_history.py)
- Use in training: When rerunning an interrupted expensive sim-based optimization from the start, replay earlier evaluations for free and continue.
- Pitfalls: Replay stops the moment x diverges from the history and real evaluations follow - the optimizer must be deterministic to help
- Pitfalls: If storeHistory==hotStart, the file is copied to a temp file to prevent overwriting

