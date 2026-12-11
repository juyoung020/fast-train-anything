# 파일 샤드를 프로세스별로 나누고(interleave·병렬 map·병렬 batch, AUTOTUNE) 배치 축을 [장치수, 장치당] 으로 (`sharded-interleaved-input-pipeline`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- 근거: [waymax/dataloader/dataloader_utils.py · tf_examples_dataset](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dataloader/dataloader_utils.py)
- 학습에 쓰는 법: 데이터 기반 시뮬(로그 재생)에서 디코딩·전처리를 CPU 병렬로 숨겨 가속기 유휴 제거
- 함정: deterministic=False 면 빠르지만 순서 비결정
- 함정: 호스트별 셔플 시드를 process_index 로 접어 넣어야 호스트 간 중복 방지

```
files = files.shard(jax.process_count(), jax.process_index())
ds = local_files.interleave(dataset_fn, num_parallel_calls=AUTOTUNE, cycle_length=AUTOTUNE, deterministic=deterministic)
ds = ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE, deterministic=deterministic)
```

