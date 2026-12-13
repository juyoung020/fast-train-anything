# Telemetry record, replay, and comparison (diff/compare/report) (`record-replay-telemetry`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Telemetry record, replay and compare (diff/compare/report)

## Cases

### [shanselman/gputaskman](../../analyses/shanselman__gputaskman.md)

- Evidence: [src/gputaskman/record.py · record](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/record.py), [src/gputaskman/replay.py · replay](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/replay.py), [src/gputaskman/compare.py · compare](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/compare.py)
- Use in training: Keep GPU-usage records of training runs and compare before and after config changes on the same metrics.

