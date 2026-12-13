# Return output buffers with sync events attached; the next GPU/NPU stage waits on the event without a host wait (`event-fence-async-chaining`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `host-sync`
- Repositories: 1

Also known as: Return output buffers with attached sync events; the next GPU/NPU stage waits on the event without host blocking

## Cases

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- Evidence: [litert/runtime/compiled_model.cc · LiteRtCompiledModelT::Run (async / HasEvent / Wait)](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc), [litert/cc/litert_event.h · Event](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_event.h)
- Use in training: Chain preprocessing (GPU), policy inference and postprocessing via events, running back-to-back without CPU sync
- Pitfalls: In sync mode events are waited on indefinitely; async must be enabled at every pipeline stage to benefit

```
if (async) {
  async = false;
  for (auto& tb : output_buffers) async |= tb->HasEvent();
} else {
  for (auto& tb : output_buffers)
    if (tb->HasEvent()) event->Wait(/*timeout_in_ms=*/-1);
}
```

