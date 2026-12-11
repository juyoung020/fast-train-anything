# 토큰화를 학습 전에 끝내 uint16/32 토큰 파일로 저장하고 memmap으로 seq+1 토큰을 순차 읽기, 데이터셋 혼합 인덱스는 시드·가중치 키로 캐시 (`pretokenized-memmap-dataset`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `preprocessing-cost`
- 사용 저장소: 5개

다른 이름: MMapIndexedDataset — .bin 토큰 + .idx 오프셋을 np.memmap, 시작 시 파일을 한 번 훑어 페이지 캐시 예열(_warmup_mmap_file, skip_warmup 옵션) / prepare.py가 GPT-2 BPE로 train.bin/val.bin(uint16)을 미리 만들고 학습은 랜덤 오프셋 슬라이스만 / 사전 토큰화 numpy 파일 + 문서 연결·청크·패킹 인스턴스 소스를 조합하는 데이터 파이프라인 / 오프라인 전처리 권장 + Grain 워커 수 튜닝, Megatron mmap 입력 지원 / 토큰화를 학습 전에 끝내 uint16/32 토큰 파일로 저장하고 memmap으로 seq+1 토큰을 순차 읽기, 데이터셋 혼합 인덱스는 시드·가중치 키로 캐시

## 사례

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- 근거: [docs/guides/data_input_pipeline/data_pipeline_perf.md · Pre-process offline](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md)
- 학습에 쓰는 법: 학습 중엔 가벼운 전처리만.

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- 근거: [megatron/data/indexed_dataset.py · MMapIndexedDataset / _warmup_mmap_file](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/indexed_dataset.py)
- 학습에 쓰는 법: 학습 중 디스크 첫 접근 지연을 시작 전에 처리.
- 함정: 예열은 큰 데이터에서 시작 시간을 늘린다 — skip_warmup.

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- 근거: [src/olmo_core/data/numpy_dataset.py · NumpyDatasetBase](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/data/numpy_dataset.py), [src/olmo_core/data/composable/packing_instance_source.py · packing instance source](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/data/composable/packing_instance_source.py)
- 학습에 쓰는 법: 토큰화·패킹을 학습 전 단계로.

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- 근거: [src/nanotron/data/nanoset.py · Nanoset.__getitem__ / build_nanoset_index (cached_data)](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/data/nanoset.py), [src/nanotron/data/tokenized_bytes.py · DatatroveFolderDataset 사용](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/data/tokenized_bytes.py)
- 학습에 쓰는 법: 학습 루프 안 토큰화·디코딩을 없애고 바이트 슬라이스만 남긴다 — 데이터로더 워커 수도 줄어든다.
- 함정: 인덱스 캐시 키에 폴더·가중치·시드가 다 들어가야 잘못된 캐시 재사용을 피한다.

```
dataset = self.dataset_index[idx]
sample_idx = self.dataset_sample_index[idx]
actual_sample = sample_idx % self.dataset_lengths[dataset]
return self.datatrove_datasets[dataset][actual_sample]
```

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- 근거: [data/openwebtext/prepare.py · prepare](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/data/openwebtext/prepare.py), [train.py · get_batch (np.memmap uint16)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- 학습에 쓰는 법: 토큰화를 학습 시간 밖으로.

