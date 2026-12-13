# When the link backs up, send only the newest copy of state messages and drop stale ones (+mavlinkX compression, RADIO_STATUS flow control) (`freshest-state-first`)

- Category: `data-pipeline`
- Bottleneck: `network-bandwidth`, `tail-latency`
- Repositories: 1

Also known as: When the link backs up, send only the latest copy of status messages first and drop older ones (+ mavlinkX compression, RADIO_STATUS flow control)

## Cases

### [TetherLRS/TetherLRS](../../analyses/TetherLRS__TetherLRS.md)

- Evidence: [README.md · optionally the freshest copy of state messages first when the link falls behind](https://github.com/TetherLRS/TetherLRS/blob/329048bf2b9ab6716df661a1686e5668e90d39dc/README.md)
- Use in training: When bandwidth between asynchronous actor and learner runs short, send weights and state as overwrite-latest-only copies to bound latency

