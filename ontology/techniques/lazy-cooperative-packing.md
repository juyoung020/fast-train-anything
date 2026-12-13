# compare_exchange_strong on a packing state array (kNotStarted/kInProgress/kFinished) (`lazy-cooperative-packing`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `memory-roundtrip`
- Repositories: 1

Also known as: compare_exchange_strong on a packing state array (kNotStarted/kInProgress/kFinished); the first thread using a block packs that row/column panel, others move on without waiting

## Cases

### [google/ruy](../../analyses/google__ruy.md)

- Evidence: [ruy/trmul.cc · TryPack / EnsurePacked](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/trmul.cc)
- Use in training: Pack on demand during compute instead of a separate 'pack phase → barrier → compute phase', removing barriers
- Pitfalls: State bytes are contiguous so false sharing within the Arm exclusive reservation granule (64B) → weak CAS fails spuriously often, so strong is used
- Pitfalls: Per-thread local_already_packed skips most atomic ops entirely

```
// On a typical ARM CPU, an exclusives reservation granule is 64 bytes, so a lot of
// false-sharing may happen. Using compare_exchange_weak would thus result in often having
// TryPack return 'false' when it could instead have done the packing work
if (status.compare_exchange_strong(exchanged_status, PackingStatus::kInProgress,
        std::memory_order_acq_rel, std::memory_order_acquire)) {
  params_->RunPack(side, tuning, start, end);
```

