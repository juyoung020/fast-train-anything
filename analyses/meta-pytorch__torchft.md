# meta-pytorch/torchft

- URL: https://github.com/meta-pytorch/torchft
- commit: `a863f8b6b3d8347e71b9265e4ab07489136cda88`
- relevance: core

## 개요

Meta의 스텝 단위 장애 허용 라이브러리. Rust 라이트하우스가 복제 그룹 쿼럼을 매 스텝 정하고, 고장 난 그룹만 빼고 학습을 계속하며 새 그룹은 살아 있는 피어에서 체크포인트를 받아 복구한다. FT-DDP/HSDP, LocalSGD, (Streaming) DiLoCo, FP8 양자화 reduce-scatter 포함.

## 기법

### per-step-fault-tolerant-quorum — 매 스텝 쿼럼(라이트하우스 하트비트)으로 복제 그룹 구성을 바꾸고, 쿼럼 계산은 정방향과 겹쳐 비동기로

- 분류 `multi-device`, 병목 straggler, gpu-idle, host-sync
- 근거: [src/lighthouse.rs · Lighthouse quorum](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/src/lighthouse.rs)
- 근거: [torchft/manager.py · Manager.start_quorum / _async_quorum (use_async_quorum=True, ThreadPoolExecutor max_workers=1)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)

```
use_async_quorum: whether to run the quorum asynchronously during the forward pass
self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_quorum")
```
- 함정: 복제 차원(DDP/HSDP의 replicate 축)에서만 장애 허용, 샤드 축 안의 고장은 그 그룹 전체가 빠진다
- 함정: should_commit 투표가 모두 성공해야 optimizer.step 적용 — 실패 스텝은 버림
- 학습에 쓰는 법: 수백 GPU 이상에서 한 노드 고장 때 전체 재시작(체크포인트 로드) 대신 그 그룹만 빼고 다음 스텝 계속.

### live-peer-checkpoint-recovery — 새로 합류·복구하는 그룹이 디스크 체크포인트 대신 살아 있는 피어에게서 HTTP/ProcessGroup 으로 상태를 직접 받음(별도 recovery 스트림)

- 분류 `data-pipeline`, 병목 gpu-idle, serialization
- 근거: [torchft/checkpointing/pg_transport.py · PGTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/pg_transport.py)
- 근거: [torchft/checkpointing/http_transport.py · HTTPTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/http_transport.py)
- 근거: [torchft/manager.py · _recovery_stream / allow_heal](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)
- 함정: 치유 중인 스텝의 기울기는 평균에 넣지 않도록 participating 수를 다시 계산
- 학습에 쓰는 법: 스팟/선점 인스턴스 학습에서 재합류 시간을 체크포인트 로드 시간보다 줄인다.

### streaming-diloco-fragment-sync — 모델을 조각으로 나눠 조각마다 다른 오프셋에 바깥(outer) 동기화, 동기화는 별도 스트림에서 sync_delay 스텝만큼 늦게 적용해 계산과 겹침

- 분류 `communication-overlap`, 병목 communication, network-bandwidth
- 근거: [torchft/local_sgd.py · _StreamingDiLoCoFragment (fragment_sync_offset, fragment_sync_delay, fragment_update_alpha, should_quantize, _stream)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/local_sgd.py)

```
if fragment_sync_offset > sync_every:
    raise ValueError("Fragment must be synced once before `sync_every` steps")
self._stream = torch.cuda.Stream() ...  # Recorded on `_stream` to wait for allreduce to finish
```
- 함정: sync_delay 동안 오래된 의사-기울기를 적용 — fragment_update_alpha 로 섞는다
- 학습에 쓰는 법: 느린 노드 간 망(데이터센터 간)에서 전체 동기 DDP 대신 H 스텝마다 조각별 평균.

### low-precision-communication — FP8 양자화 reduce-scatter — 행 단위 스케일로 FP8(또는 int8) 양자화 → all-to-all → 받은 쪽에서 FP32로 풀어 합산 → 원래 정밀도로

- 분류 `communication-overlap`, 병목 communication, network-bandwidth
- 근거: [torchft/collectives.py · reduce_scatter_quantized](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/collectives.py)
- 근거: [torchft/quantization.py · _fused_kernel_quantize_into_fp8 / _fused_kernel_reduce_fp8 (Triton, BLOCK_SIZE_T=2048, FP8 max 448)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/quantization.py)

```
1. Quantize ... 2. Distribute chunks of quantized tensors to all ranks using all-to-all
3. Reduce chunks locally in higher precision after dequantization
```
- 함정: SM90 미만은 FP8 대신 int8(최대 127)로 대체
- 함정: AVG·SUM 만 지원
- 학습에 쓰는 법: DiLoCo 바깥 동기화처럼 드문 대용량 평균의 전송량을 1/4로.

## 검증

- unit: torchft/local_sgd_integ_test.py — 복제 그룹을 일부러 죽였다 살리며 DiLoCo/LocalSGD 결과 일관성 확인

## 측정 방법

- checkpointing/*_bench.py 로 HTTP 대 PG 전송 대역폭을 따로 잰다

## 반면교사

- 고장 한 번에 전체 작업 재시작 — 큰 클러스터에서는 하루 수회 고장이 나므로(Llama 3 54일 419회) 재시작 비용이 누적 (README.md)

## 메모

- examples/slurm/punisher.py 로 무작위 프로세스를 죽여 장애 허용을 시험한다.
