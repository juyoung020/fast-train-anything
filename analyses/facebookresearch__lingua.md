# facebookresearch/lingua

- URL: https://github.com/facebookresearch/lingua
- commit: `437d680e521873bb5971067148a69587790da853`
- relevance: core

## 개요

Meta 연구용 최소 LLM 학습 코드. FSDP2+compile+Float8+연산 단위 선택적 재계산, 다중 프로세스 데이터 선읽기, 커스텀 CUDA 스캔을 torch.compile 친화적으로 감싸는 법, MFU/HFU 자동 프로파일.

## 기법

### selective-activation-checkpoint — 연산 단위 SAC 정책 — mm·_scaled_mm·플래시 어텐션·reduce_scatter 출력만 저장(MUST_SAVE), 나머지는 재계산

- 분류 `memory-saving`, 병목 activation-memory
- 근거: [lingua/distributed.py · default_no_recompute_ops / get_default_policy](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)

```
return (CheckpointPolicy.MUST_SAVE if func in no_recompute_ops
        else CheckpointPolicy.PREFER_RECOMPUTE)
```
- 학습에 쓰는 법: 비싼 GEMM·어텐션·통신 결과만 남기고 원소별 연산은 다시 계산해 메모리를 줄인다.

### custom-op-fake-for-compile — 외부 CUDA 커널을 torch.library.custom_op + register_fake 로 감싸 torch.compile 그래프 끊김 없이 사용

- 분류 `jit-compilation`, 병목 python-overhead, recompilation
- 근거: [apps/fastRNN/component/compilable_scan.py · scan_fwd / _scan_fwd_fake](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/apps/fastRNN/component/compilable_scan.py)

```
@torch.library.custom_op("scan::scan_fwd", mutates_args=(), device_types="cuda")
@scan_fwd.register_fake
```
- 함정: fake 함수의 출력 모양·dtype이 실제와 다르면 컴파일 결과가 틀린다
- 학습에 쓰는 법: 직접 짠 커널(스캔·충돌 등)을 compile 된 학습 스텝에 넣을 때.

### zero-redundancy-optimizer — 층마다 fully_shard, 마지막 층만 reshard_after_forward=False

- 분류 `parallelism-data`, 병목 memory-capacity, communication
- 근거: [lingua/distributed.py · default_fsdp_grouping_plan](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)
- 학습에 쓰는 법: 마지막 층은 역전파 첫 단계에서 바로 다시 쓰므로 다시 모으지 않는다.

### async-prefetch-overlap — 읽기→소스 샘플→토큰화→고정 길이 패킹→배치 선읽기를 별도 프로세스(Queue)로, 재개 가능한 상태 저장

- 분류 `data-pipeline`, 병목 dataloader-stall, preprocessing-cost
- 근거: [lingua/data.py · pack_tokens / prefetch_data_loader (multiprocessing Process, Queue)](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/data.py)
- 학습에 쓰는 법: 토큰화를 학습 프로세스 밖으로 빼서 GPU 가 데이터 기다리지 않게.

## 측정 방법

- lingua/profiling.py 가 xformers 프로파일러로 MFU·HFU 를 자동 계산

## 메모

- 2025-07 이후 갱신 없음(연구용 스냅샷).
