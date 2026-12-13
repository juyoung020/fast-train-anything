# A dedicated signal thread drains engine->Python callbacks from a buffer in bulk (take_all); engine thread continues without lock or GIL waits (`batched-signal-thread`)

- Category: `thread-sync-reduction`
- Bottleneck: `gpu-idle`, `lock-contention`, `python-overhead`
- Repositories: 1

Also known as: A dedicated signal thread drains engine→Python callbacks from a buffer at once (take_all) and runs them — engine thread continues without lock/GIL waits

## Cases

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- Evidence: [src/turbomind/engine/gateway.cc · Gateway::signal_thread_entry, Gateway::notify](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/engine/gateway.cc)
- Use in training: Batch log, metric and checkpoint notifications on a separate thread in the training loop so the GPU loop never waits on Python callbacks
- Pitfalls: callback order is kept but latency can grow by one batch

```
std::vector<Signal> signals = signal_buffer_.take_all(abort);
...
auto ctx = ctx_factory_();
for (const auto& s : signals) { s(); }
```

