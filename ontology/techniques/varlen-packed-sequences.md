# 배치를 하나의 평탄 시퀀스로 이어붙이고 cu_seqlens 로 경계 전달 (`varlen-packed-sequences`)

- 분류: `scheduling-batching`
- 병목: `activation-memory`, `compute-bound`, `memory-bandwidth`, `preprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 3개

다른 이름: FSDP 순전파 전에 패딩 토큰을 제거(unpad)하고 가변 길이 어텐션 사용 / 가변 길이 시퀀스를 패딩 없이 이어 붙이고 cu_seqlens(누적 경계)로 커널이 bos/eos 를 읽음 / 배치를 하나의 평탄 시퀀스로 이어붙이고 cu_seqlens 로 경계 전달

## 사례

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- 근거: [fla/ops/utils/index.py · prepare_chunk_indices / prepare_cu_seqlens_from_mask](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/utils/index.py), [fla/ops/common/chunk_h.py · IS_VARLEN (bos, eos)](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- 학습에 쓰는 법: 길이가 다른 에피소드를 패딩 없이 이어 붙여 낭비 연산과 마스크 처리를 없앤다
- 함정: 청크 인덱스 계산에 cu_seqlens_cpu 를 넘기면 GPU→CPU 동기화를 피함(인자 제공)

```
bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
chunk_counts = (prepare_lens(src) + (chunk_size - 1)).div(chunk_size, rounding_mode='floor')
```

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Padding-free](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 패킹과 달리 샘플을 자르지 않고 패딩만 제거
- 함정: DPO 리팩터 후 일시 비활성(경고 후 패딩으로 폴백)

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [docs/perf/perf_tuning.rst · Enable remove padding (sequence packing)](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- 학습에 쓰는 법: 패딩 비율만큼 순·역전파 연산을 덜어낸다
- 함정: 미지원 아키텍처는 tests/models/test_transformer.py 에 설정을 추가해 패딩/비패딩 출력 대조부터

