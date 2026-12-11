# 리플레이 버퍼 다음 배치를 스레드 풀로 미리 샘플(+pin_memory) (`async-prefetch-overlap`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `host-sync`, `pcie-transfer`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 로더 풀이 빠진 블록을 읽는 동안 상주분 계산, 배치당 한 번만 읽기 / 리플레이 버퍼 다음 배치를 스레드 풀로 미리 샘플(+pin_memory)

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [README.md · Never wait for the disk twice (pread 1회, loader pool, router-lookahead)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md), [c/cu_tier.h · cut_stream_prefetch](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/cu_tier.h)
- 학습에 쓰는 법: 디스크/호스트에서 오는 데이터(오프라인 RL 데이터셋 등)는 다음 배치를 계산 중에 미리 읽고 같은 블록을 배치 내 한 번만 가져온다.
- 함정: 상주 디코드에선 층 앞 프리페치가 PCIe·어텐션과 경합해 -2.5%(failure ledger) — 실제 콜드 미스가 있을 때만

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/data/replay_buffers/replay_buffers/base.py · ReplayBuffer.__init__ (prefetch, _prefetch_queue, ThreadPoolExecutor)](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/data/replay_buffers/replay_buffers/base.py)
- 학습에 쓰는 법: 오프폴리시 학습에서 샘플링·인덱싱을 업데이트와 겹친다.
- 함정: prefetch 쓰려면 batch_size 를 생성자에서 지정해야 함

