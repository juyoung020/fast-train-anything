# Sample stacks by reading target process memory externally (no instrumentation) (`out-of-process-sampling`)

- Category: `diagnose`
- Bottleneck: `measurement-error`, `python-overhead`
- Repositories: 1

Also known as: Sample stacks by reading target process memory externally (no instrumentation code)

## Cases

### [benfred/py-spy](../../analyses/benfred__py-spy.md)

- Evidence: [src/python_spy.rs · PythonSpy::_get_stack_traces](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_spy.rs), [src/python_bindings/v3_12_0.rs · bindgen-generated interpreter structs](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_bindings/v3_12_0.rs)
- Use in training: Attach py-spy record/dump to long-running RL training processes to immediately find Python-side bottlenecks (env step, logging, dataloader)
- Pitfalls: --nonblocking does not pause the target, but reads are not atomic, occasionally yielding partial stacks or error samples
- Pitfalls: Requires ptrace permission on Linux (SYS_PTRACE in containers)

```
let _lock = if self.config.blocking == LockingStrategy::Lock {
    Some(self.process.lock().context("Failed to suspend process")?)
} ...
.copy_struct(self.layout.threads_head_address)
```

