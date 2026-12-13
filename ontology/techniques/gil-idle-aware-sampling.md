# Read OS thread state and the GIL-holding thread together to separate idle and GIL-wait samples (`gil-idle-aware-sampling`)

- Category: `diagnose`
- Bottleneck: `dataloader-stall`, `python-overhead`
- Repositories: 1

Also known as: Read OS thread state together with the GIL-holding thread to separate idle and GIL-wait samples

## Cases

### [benfred/py-spy](../../analyses/benfred__py-spy.md)

- Evidence: [src/python_spy.rs · thread_activity, get_gil_threadid, gil_only](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_spy.rs)
- Use in training: If %GIL is near 100%, Python thread parallelism is pointless -> move to multiprocessing, native code, or GPU
- Pitfalls: Work done by extension modules after releasing the GIL is invisible in --gil mode
- Pitfalls: IO-blocking calls may not register as idle (README)

