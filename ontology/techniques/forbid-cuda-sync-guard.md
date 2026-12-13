# Wrap the hot path in a forbid_cuda_sync() scope using torch.cuda.set_sync_debug_mode('error') (`forbid-cuda-sync-guard`)

- Category: `verification`
- Bottleneck: `host-sync`
- Repositories: 1

Also known as: Wrap hot paths in a forbid_cuda_sync() scope with torch.cuda.set_sync_debug_mode('error') — hidden host syncs raise immediately (per-thread stack arbitration makes nesting/interleaving safe)

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [tests/test_cuda_sync_guards.py · forbid_cuda_sync / allow_cuda_sync / _sync_debug_arbiter](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/tests/test_cuda_sync_guards.py)
- Use in training: Catch hidden syncs like .item()/.tolist()/bool(tensor) inside training steps in CI.
- Pitfalls: Global save/restore of the mode leaks error across threads — needs a per-thread stack arbiter (pinned by tests).

```
with forbid_cuda_sync():
    assert fake_mode["mode"] == "error"
    with allow_cuda_sync():  # inner allow overrides outer forbid
        assert fake_mode["mode"] == "default"
```

