# Intercept pthread_create via LD_PRELOAD to pin new threads to chosen cores, excluding management threads by skip mask (`pthread-create-pinning`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `load-imbalance`, `thread-oversubscription`
- Repositories: 1

Also known as: Intercept pthread_create via LD_PRELOAD to pin new threads to given cores, excluding management threads with a skip mask

## Cases

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- Evidence: [src/pthread-overload/pthread-overload.c · pthread_create, pin_skip_mask (LIKWID_SKIP)](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/src/pthread-overload/pthread-overload.c)
- Use in training: In multi-process/thread env collectors, pin threads one per physical core to remove oversubscription and cache migration
- Pitfalls: Pinning even the management (shepherd) threads created by OpenMP/MPI runtimes overlaps them with compute threads -> skip mask

```
pthread_create_orig = dlsym(RTLD_NEXT, "pthread_create");
const char *skip_str = getenv("LIKWID_SKIP");
if (skip_str) pin_skip_mask = strtoull(skip_str, NULL, 16);
// If the current thread is in the skip mask, do not pin it.
```

