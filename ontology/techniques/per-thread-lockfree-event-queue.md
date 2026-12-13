# Write instrumentation events directly to per-thread-token lock-free queue slots, update only tail with release (`per-thread-lockfree-event-queue`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `lock-contention`, `measurement-error`
- Repositories: 1

Also known as: Write instrumentation events directly into a lock-free queue slot of a per-thread token and update only the tail with release

## Cases

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- Evidence: [public/client/TracyProfiler.hpp · TracyLfqPrepare, TracyLfqCommit](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.hpp), [public/client/TracyScoped.hpp · ScopedZone::ScopedZone](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyScoped.hpp), [public/client/tracy_concurrentqueue.h · moodycamel::ConcurrentQueue](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/tracy_concurrentqueue.h)
- Use in training: In instrumenting multithreaded environment sims and replay buffers, minimize observation impact with lock-free recording
- Pitfalls: With fibers it switches to a global serial queue (QueueSerial, with a lock) so cost increases
- Pitfalls: If no server is connected, m_active=false skips the zone itself (on-demand mode)

```
auto __token = tracy::GetToken();
auto& __tail = __token->get_tail_index();
auto item = __token->enqueue_begin( __magic );
tracy::MemWrite( &item->hdr.type, _type )
...
__tail.store( __magic + 1, std::memory_order_release )
```

