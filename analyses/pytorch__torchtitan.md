# pytorch/torchtitan — PyTorch 네이티브 대규모 학습

## 개요
FSDP2·TP/SP·AsyncTP·PP·CP·torch.compile·Float8을 조합하는 Meta의 레퍼런스 학습기. 가장 값진 점은 기법을 하나씩 켰을 때의 TPS·메모리 증분 표.

## 속도 주장 (docs/benchmarks)
| 설정 | TPS/GPU | 메모리 |
|---|---|---|
| 8B, 8xH100, FSDP | 5,762 | 82.4 |
| + torch.compile | 6,667 | 77.0 |
| + Float8 | 8,532 | 76.8 |
| 70B 256GPU 2D | 829 | 71.9 |
| + AsyncTP | 876 | 67.6 |
| 405B 512GPU 1F1B | 100 | 82.5 |
| Interleaved 1F1B | 128 | 72.7 |
AsyncTP 단독: bf16 1.09~1.10x, float8 tensorwise 1.10~1.16x. FP8 없이 MFU 33~39%.

## 기법
1. **FSDP2** (`distributed/fsdp.py`): 블록 단위 `fully_shard`, MixedPrecisionPolicy, 마지막 블록은 곧 다시 프리페치되므로 정방향 후 재샤딩 안 함.
2. **블록 단위 compile** (`distributed/local_compile.py`): 반복 블록만 컴파일해 재사용.
3. **Float8 Linear**(torchao): compile 위에 +28%.
4. **AsyncTP**: TP 통신을 GEMM 청크와 겹치는 컴파일러 패스.
5. **PP 스케줄**: 인터리브 1F1B가 +28% TPS, 메모리 −10 GiB.
6. **선언적 remat 정책** (`distributed/activation_remat.py`): 영역별 저장/재계산/CPU 오프로드/양자화 저장, 블록별 덮어쓰기.
7. **수동 GC** (`tools/garbage_collector.py`): 자동 GC 끄고 모든 랭크 같은 스텝에 수집 → 낙오자 제거.
8. **CP**: 8B를 seq 262K까지.

## 검증·측정
TPS는 90번째 반복에서 읽음, 벤치 문서에 의존 저장소 커밋 해시 기록. 배치 불변 모드(`batch_invariant.py`).

## 반면교사
FP8+BF16 혼용 시 MFU는 정의가 모호 — TPS를 쓰라고 문서가 직접 지적.

## 학습에 쓰는 법
단계별로 켜고 TPS·메모리를 표로 남기는 방식 자체가 모범. RL 학습기에도 수동 GC·블록 compile은 바로 적용 가능.

## 출처
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/llama3_h100_202412_torchtitan.md
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/fsdp.py
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/activation_remat.py
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/local_compile.py
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/tools/garbage_collector.py
