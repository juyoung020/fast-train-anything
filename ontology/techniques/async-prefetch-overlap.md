# 파이프라인 실행기가 다음 배치를 미리 계산해 큐(prefetch_queue_depth, 기본 2)에 쌓음 (`async-prefetch-overlap`)

- 분류: `async-pipelining`
- 병목: `dataloader-stall`, `gpu-idle`, `host-sync`, `network-bandwidth`, `pcie-transfer`, `preprocessing-cost`
- 사용 저장소: 11개

다른 이름: ThreadPoolExecutor 프리페치(num_threads, prefetch_buffer_size), 실행 중 크기 변경 가능 / asyncio 생산자가 prefetch_size(32)개씩 배치를 미리 꺼내 max_buffered_batches(64)까지 버퍼, BackgroundIterator로 학습 스레드와 분리, jax.make_array_from_callback으로 장치 샤드 직접 생성, 느리면 watchdog 경고 / memmap에서 배치를 뽑아 pin_memory().to(non_blocking=True), GPU가 정방향을 도는 동안 다음 배치를 즉시 가져옴 / 로더 풀이 빠진 블록을 읽는 동안 상주분 계산, 배치당 한 번만 읽기 / 리플레이 샘플을 여러 스레드가 장치로 device_put(샤딩 포함)해 버퍼 5개 미리 채움 / 배경 스레드가 next(dataloader)+전용 스트림 non_blocking H2D, 계산 스트림 wait_stream + record_stream 으로 수명 보장 / 백그라운드 스레드가 batches_ahead 만큼 미리 만든 배치를 큐에 쌓음 / 별도 CUDA 스트림에서 다음 배치를 non_blocking H2D 복사, 현재 배치 계산과 겹침 / 워커마다 predownload(기본 8 x 배치) 표본만큼 샤드를 미리 내려받는 다운로드 스레드 / 읽기→소스 샘플→토큰화→고정 길이 패킹→배치 선읽기를 별도 프로세스(Queue)로, 재개 가능한 상태 저장 / 파이프라인 실행기가 다음 배치를 미리 계산해 큐(prefetch_queue_depth, 기본 2)에 쌓음

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [README.md · Never wait for the disk twice (pread 1회, loader pool, router-lookahead)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md), [c/cu_tier.h · cut_stream_prefetch](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/cu_tier.h)
- 학습에 쓰는 법: 디스크/호스트에서 오는 데이터(오프라인 RL 데이터셋 등)는 다음 배치를 계산 중에 미리 읽고 같은 블록을 배치 내 한 번만 가져온다.
- 함정: 상주 디코드에선 층 앞 프리페치가 PCIe·어텐션과 경합해 -2.5%(failure ledger) — 실제 콜드 미스가 있을 때만

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [dali/pipeline/executor/async_pipelined_executor.cc · AsyncPipelinedExecutor](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/executor/async_pipelined_executor.cc), [docs/advanced_topics_performance_tuning.rst · Prefetching Queue Depth](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- 학습에 쓰는 법: 데이터 준비와 학습 스텝을 겹치고, 변동이 크면 큐 깊이를 3~4 로
- 함정: 큐 깊이를 늘리면 메모리도 그만큼 증가, 배치별 처리 시간 변동이 클 때만 늘림

### [deepseek-ai/DeepSpec](../../analyses/deepseek-ai__DeepSpec.md)

- 근거: [deepspec/data/cuda_prefetcher.py · CUDAPrefetcher](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/cuda_prefetcher.py)
- 학습에 쓰는 법: 어떤 학습 루프든 데이터 로딩·전송을 계산과 겹치는 최소 구현.
- 함정: record_stream 없으면 캐싱 할당기가 텐서를 재활용해 오염.

```
current.wait_stream(self.stream)
for value in batch.values():
    value.record_stream(current)
self._thread = Thread(target=self._fetch_and_transfer, daemon=True)
```

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- 근거: [lingua/data.py · pack_tokens / prefetch_data_loader (multiprocessing Process, Queue)](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/data.py)
- 학습에 쓰는 법: 토큰화를 학습 프로세스 밖으로 빼서 GPU 가 데이터 기다리지 않게.

### [google-deepmind/acme](../../analyses/google-deepmind__acme.md)

- 근거: [acme/jax/utils.py · prefetch(buffer_size=5, num_threads), multi_device_put, keep_key_on_host](https://github.com/google-deepmind/acme/blob/59d9a6769d9b082c636186e14fa27a557eca0703/acme/jax/utils.py)
- 학습에 쓰는 법: 학습자 스텝 동안 다음 배치 전송

### [google/grain](../../analyses/google__grain.md)

- 근거: [grain/_src/python/dataset/transformations/prefetch.py · ThreadPrefetchIterator / _set_prefetch_buffer_size / _set_num_threads](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/prefetch.py)
- 학습에 쓰는 법: 스레드 프리페치를 기본으로, CPU 무거운 변환만 프로세스로

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- 근거: [train.py · get_batch / "immediately async prefetch next batch while model is doing the forward pass"](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- 학습에 쓰는 법: DataLoader 워커 없이도 사전 토큰화 + memmap 랜덤 슬라이스 + 비동기 H2D로 GPU 유휴 제거.
- 함정: memmap을 배치마다 다시 만든다(메모리 누수 회피, 주석).

```
# pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
...
X, Y = get_batch('train')   # inside micro-step loop, after forward launch
```

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- 근거: [ffcv/loader/epoch_iterator.py · EpochIterator (output_queue = Queue(batches_ahead))](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py)
- 학습에 쓰는 법: 데이터 준비 스레드 하나 + 큐로 GPU 유휴 제거

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- 근거: [src/levanter/data/loader.py · DataLoader (max_buffered_batches=64, prefetch_size=32), _produce_batches, run_and_report_slowness](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/loader.py)
- 학습에 쓰는 법: 호스트 데이터 준비를 비동기 생산자로 떼고, 장치 배열은 샤드별 콜백으로 바로 만든다.

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- 근거: [algoperf/data_utils.py · PrefetchedWrapper.prefetched_loader](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/algoperf/data_utils.py)
- 학습에 쓰는 법: CPU 데이터로더를 쓸 수밖에 없을 때 H2D 복사를 계산 뒤에 숨긴다.
- 함정: 추정: 보조 스트림에서 만든 텐서를 기본 스트림에서 쓰면서 record_stream 을 부르지 않음 — 캐싱 할당기가 메모리를 일찍 재사용할 위험(현재 구조는 다음 반복까지 참조를 쥐고 있어 실제 문제는 드묾)
- 함정: 핀 메모리(DataLoader pin_memory=True)여야 non_blocking 이 진짜 비동기

```
with torch.cuda.stream(stream):
    next_inputs = next_inputs.to(self.device, dtype=torch.float, non_blocking=True)
if not first: yield inputs, targets
torch.cuda.current_stream().wait_stream(stream)
```

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- 근거: [streaming/base/dataset.py · predownload / ThreadPoolExecutor](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py)
- 학습에 쓰는 법: 원격 데이터 학습에서 다운로드를 스텝과 겹친다
- 함정: predownload < batch_size 면 경고

