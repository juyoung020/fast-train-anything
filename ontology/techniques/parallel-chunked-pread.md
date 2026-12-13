# Split large I/O into 4MiB jobs for parallel pread/pwrite on a thread pool, bypass the pool below 1MiB (`parallel-chunked-pread`)

- Category: `cpu-parallel`
- Bottleneck: `dataloader-stall`, `latency-bound`, `thread-oversubscription`
- Repositories: 1

Also known as: Split large I/O into 4MiB tasks for parallel pread/pwrite on a thread pool, bypassing the pool for under 1MiB

## Cases

### [rapidsai/kvikio](../../analyses/rapidsai__kvikio.md)

- Evidence: [cpp/include/kvikio/detail/parallel_operation.hpp · submit_task / parallel_io](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/parallel_operation.hpp), [cpp/include/kvikio/defaults.hpp · task_size (default 4 MiB) / gds_threshold (default 1 MiB)](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/defaults.hpp)
- Use in training: Parallelize large file reads in fixed-size pieces and do small reads directly since thread-switch cost is larger
- Pitfalls: With opportunistic Direct I/O, the task size must be a multiple of the page (4KiB) to avoid the buffered-I/O fallback

```
* In order to improve performance of small IO, `.pread()` and `.pwrite()` implement a shortcut
* that circumvent the threadpool and use the POSIX backend directly.
* ... If not set, the default value is 1 MiB.
```

