# Background thread runs next(dataloader) + non_blocking H2D on a dedicated stream (`async-prefetch-overlap`)

- Category: `async-pipelining`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `host-sync`, `network-bandwidth`, `pcie-transfer`, `preprocessing-cost`
- Repositories: 11

Also known as: A download thread per worker that predownloads shards for predownload (default 8 x batch) samples / An asyncio producer pulls batches prefetch_size (32) at a time and buffers up to max_buffered_batches (64), separated from the training thread by BackgroundIterator, device shards created directly with jax.make_array_from_callback, watchdog warning if slow / Background thread does next(dataloader) + non_blocking H2D on a dedicated stream; compute stream wait_stream + record_stream guarantee lifetimes / Background thread queues batches built batches_ahead in advance / Compute resident parts while the loader pool reads missing blocks; read only once per batch / Copy the next batch with non_blocking H2D on a separate CUDA stream, overlapping it with current-batch compute / Multiple threads device_put replay samples to device (with sharding), prefilling 5 buffers / Read → source sampling → tokenize → fixed-length packing → batch prefetch in separate processes (Queue), with resumable state / Sample batches from memmap with pin_memory().to(non_blocking=True), fetching the next batch immediately while the GPU runs forward / The pipeline executor precomputes the next batch and queues it (prefetch_queue_depth, default 2) / ThreadPoolExecutor prefetch (num_threads, prefetch_buffer_size), resizable at runtime

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [README.md · Never wait for the disk twice (single pread, loader pool, router-lookahead)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md), [c/cu_tier.h · cut_stream_prefetch](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/cu_tier.h)
- Use in training: For data coming from disk/host (offline RL datasets, etc.), prefetch the next batch during compute and fetch each block only once per batch.
- Pitfalls: in resident decode, pre-layer prefetch contends with PCIe and attention, -2.5% (failure ledger) — only when real cold misses exist

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [dali/pipeline/executor/async_pipelined_executor.cc · AsyncPipelinedExecutor](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/executor/async_pipelined_executor.cc), [docs/advanced_topics_performance_tuning.rst · Prefetching Queue Depth](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- Use in training: Overlap data preparation with the training step, and use a queue depth of 3-4 if variance is large
- Pitfalls: A deeper queue increases memory by the same factor; deepen it only when per-batch processing time varies a lot

### [deepseek-ai/DeepSpec](../../analyses/deepseek-ai__DeepSpec.md)

- Evidence: [deepspec/data/cuda_prefetcher.py · CUDAPrefetcher](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/cuda_prefetcher.py)
- Use in training: Minimal implementation to overlap data loading/transfer with compute in any training loop.
- Pitfalls: Without record_stream the caching allocator reuses tensors and corrupts data.

```
current.wait_stream(self.stream)
for value in batch.values():
    value.record_stream(current)
self._thread = Thread(target=self._fetch_and_transfer, daemon=True)
```

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- Evidence: [lingua/data.py · pack_tokens / prefetch_data_loader (multiprocessing Process, Queue)](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/data.py)
- Use in training: Move tokenization out of the training process so the GPU never waits on data.

### [google-deepmind/acme](../../analyses/google-deepmind__acme.md)

- Evidence: [acme/jax/utils.py · prefetch(buffer_size=5, num_threads), multi_device_put, keep_key_on_host](https://github.com/google-deepmind/acme/blob/59d9a6769d9b082c636186e14fa27a557eca0703/acme/jax/utils.py)
- Use in training: Transfer next batch during the learner step

### [google/grain](../../analyses/google__grain.md)

- Evidence: [grain/_src/python/dataset/transformations/prefetch.py · ThreadPrefetchIterator / _set_prefetch_buffer_size / _set_num_threads](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/prefetch.py)
- Use in training: Thread prefetch by default, processes only for CPU-heavy transforms

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- Evidence: [train.py · get_batch / "immediately async prefetch next batch while model is doing the forward pass"](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- Use in training: Remove GPU idle time without DataLoader workers via pre-tokenization + random memmap slices + async H2D.
- Pitfalls: Recreates the memmap every batch (avoids a memory leak, comment).

```
# pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
...
X, Y = get_batch('train')   # inside micro-step loop, after forward launch
```

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- Evidence: [ffcv/loader/epoch_iterator.py · EpochIterator (output_queue = Queue(batches_ahead))](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py)
- Use in training: One data-prep thread + a queue removes GPU idle time

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- Evidence: [src/levanter/data/loader.py · DataLoader (max_buffered_batches=64, prefetch_size=32), _produce_batches, run_and_report_slowness](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/loader.py)
- Use in training: Split host data preparation into an async producer and build device arrays directly through per-shard callbacks.

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- Evidence: [algoperf/data_utils.py · PrefetchedWrapper.prefetched_loader](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/algoperf/data_utils.py)
- Use in training: When a CPU data loader is unavoidable, hide the H2D copy behind compute.
- Pitfalls: Inferred - tensors made on the side stream are used on the default stream without calling record_stream - risk that the caching allocator reuses memory early (the current structure holds references until the next iteration so it rarely causes a real problem)
- Pitfalls: non_blocking is truly asynchronous only with pinned memory (DataLoader pin_memory=True)

```
with torch.cuda.stream(stream):
    next_inputs = next_inputs.to(self.device, dtype=torch.float, non_blocking=True)
if not first: yield inputs, targets
torch.cuda.current_stream().wait_stream(stream)
```

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- Evidence: [streaming/base/dataset.py · predownload / ThreadPoolExecutor](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py)
- Use in training: Overlap downloads with steps in remote-data training
- Pitfalls: Warning if predownload < batch_size

