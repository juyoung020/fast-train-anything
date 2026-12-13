# Trigger tracing remotely on running jobs via config file or daemon (`on-demand-trace-trigger`)

- Category: `diagnose`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Trigger tracing remotely on a running job via a config file and daemon

## Cases

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- Evidence: [libkineto/src/Config.cpp · kDefaultOnDemandConfigUpdateIntervalSecs](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/Config.cpp), [libkineto/src/ConfigLoader.cpp · ConfigLoader](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/ConfigLoader.cpp)
- Use in training: For RL training that runs for hours, capture a trace only at the moment a problem is seen without restarting
- Pitfalls: The default 5-second polling means it does not start immediately

