# mosaicml/composer

- URL: https://github.com/mosaicml/composer
- commit: `6405188805a0054b4551ec49e4919c54c971d0e8`
- relevance: core

## 개요

MosaicML(Databricks) 학습 프레임워크(보관됨). '알고리즘' 모음으로 필요한 스텝 수·스텝당 비용을 줄임 — 시퀀스 길이 워밍업 ~1.5배, 선택적 역전파, 점진적 해상도, 저정밀 LayerNorm, OOM 시 자동 마이크로배치 축소. 효과 없던 것(층 동결)도 솔직히 기록.

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| Sequence Length Warmup is able to reduce the training time of GPT-style models by ~1.5x while still achieving the same loss | unknown | GPT-2 125M | 1.5 x speedup |

## 기법

### batch-seqlen-schedule — 시퀀스 길이 워밍업 — 처음 30% 동안 길이를 선형 증가(8의 배수 유지)

- 분류 `scheduling-batching`, 병목 sample-efficiency, compute-bound
- 근거: [composer/algorithms/seq_length_warmup/seq_length_warmup.py · set_batch_sequence_length](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/seq_length_warmup/seq_length_warmup.py)
- 효과: ~1.5x (GPT-2 125M)
- 학습에 쓰는 법: LLM 초반을 짧은 시퀀스로 싸게.

### loss-based-selective-backprop — 선택적 역전파 — 정방향 손실 상위 keep(0.5) 비율 예제만 역전파, 학습 50~90% 구간에만

- 분류 `training-loop`, 병목 compute-bound, sample-efficiency
- 근거: [composer/algorithms/selective_backprop/selective_backprop.py · select_using_loss](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/selective_backprop/selective_backprop.py)
- 함정: 선택용 정방향이 추가 비용 — scale_factor 로 입력을 줄여 싸게
- 학습에 쓰는 법: 쉬운 샘플의 역전파를 건너뜀.

### progressive-input-resizing — 점진적 해상도 — 0.5배 크기로 시작, 마지막 20%는 원래 크기(4의 배수)

- 분류 `scheduling-batching`, 병목 compute-bound
- 근거: [composer/algorithms/progressive_resizing/progressive_resizing.py · ProgressiveResizing](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/progressive_resizing/progressive_resizing.py)
- 학습에 쓰는 법: 비전·관측 이미지 학습 초반 비용 절감.

### oom-adaptive-microbatch — device_train_microbatch_size='auto' — CUDA OOM 을 잡아 마이크로배치를 반으로 줄여 같은 스텝 재실행, 다른 랭크 OOM 도 동기화

- 분류 `memory-saving`, 병목 memory-capacity, developer-time
- 근거: [composer/trainer/trainer.py · _is_cuda_oom / _adjust_device_train_microbatch_size](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/trainer/trainer.py)
- 함정: FSDP 와 함께면 동기화 훅 재등록 필요(_readd_fsdp_sync_hooks)
- 학습에 쓰는 법: GPU 별로 최대 마이크로배치를 자동으로 찾는다.

### amp-dtype-per-device — 저정밀 LayerNorm — autocast 끄고 입력을 bf16/fp16 로 내려 LayerNorm 실행(융합 커널과 같은 처리량)

- 분류 `precision`, 병목 memory-bandwidth
- 근거: [composer/algorithms/low_precision_layernorm/low_precision_layernorm.py · LPLayerNorm](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/low_precision_layernorm/low_precision_layernorm.py)
- 함정: 드물게 손실 스파이크
- 학습에 쓰는 법: autocast 가 fp32 로 올리는 정규화를 저정밀로.

## 반면교사

- 층 동결 — 처리량 ~5% 늘지만 정확도 0.5-1% 하락, 파레토 개선 없음 (composer/algorithms/layer_freezing/README.md)

## 메모

- 저장소 보관(archived) 상태.
