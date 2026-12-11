# karpathy/llm.c — 순수 C/CUDA GPT-2/3 사전학습

## 개요
PyTorch 없이 GPT-2(124M~1.6B)를 C/CUDA로 학습. 루트 `train_gpt2.cu` 는 cuBLASLt·cuDNN을 쓰는 실전판, `dev/cuda/` 는 커널별 naive→최적 버전 교육 자료, `test_gpt2.cu` 는 PyTorch 대조. 레지스터·메모리 수준 요령이 짧은 코드에 다 드러나는 드문 저장소.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| PyTorch Nightly보다 약 7% 빠름 | README.md | GPU·설정 미기재 |

## 기법
### 1. Packed128 — dtype 무관 128비트 적재 (`llmc/cuda_utils.cuh`)
병목: 원소별 커널의 명령 수·대역폭. `alignas(16)` 구조체에 `int4` 를 memcpy 해 BF16이면 8개, FP32면 4개를 LDG.128 한 번으로 읽는다.
```cpp
template<class ElementType> struct alignas(16) Packed128 {
  static constexpr size_t size = sizeof(int4) / sizeof(ElementType);
  ElementType payload[size]; };
```
함정: 16B 정렬 필수, 꼬리 원소는 따로. 학습에 쓰는 법: 옵티마이저·노름·관측 정규화 커널을 이 패턴으로.

### 2. 캐시 힌트 (`load128cs/store128cs/store128cg`)
같은 행을 두 번 읽는 커널(softmax 최대·합 → 출력)에서 덮어쓰는 출력을 `__stcs` 로 써서 L2에서 두 번째 읽을 입력을 밀어내지 않게 한다.

### 3. 융합 classifier (`llmc/fused_classifier.cuh`)
- 온라인 softmax(최대가 바뀌면 합에 `exp(old-new)` 곱) 로 한 번에 최대·합.
- 손실은 정답 위치만 계산, 같은 루프에서 `(prob - indicator) * dloss` 를 로짓 자리에 덮어써 역전파 시작. 확률 텐서(B·T·V)를 만들지 않음.
- 블록 순서 역순: 직전 lm_head matmul 의 마지막 출력이 L2에 남아 있으니 거기부터.
- 경계 루프를 앞에 따로 둬서 본 루프 경계 검사 제거.
- 함정: 덮어쓰기 전 `__syncthreads` 누락 시 inf 손실(주석에 기록된 실제 버그).

### 4. BF16 확률적 반올림 AdamW (`llmc/adamw.cuh`, `stochastic_rounding`)
FP32 갱신값의 하위 16비트를 SquirrelNoise5 해시(스레드·블록 좌표+스텝 시드) 하위 16비트와 비교해 올림/내림. `lerp` 를 FMA 2개로(`fma(w,end,fma(-w,start,start))`). FP32 마스터는 ZeRO 샤드 크기로만.

### 5. 선택적 재계산 (`recompute` 0|1|2)
GELU 출력(4C 폭, 가장 큼)은 층마다 저장하지 않고 버퍼 하나 공유 + 역전파에서 `gelu_forward` 재호출. 2면 LayerNorm까지.

### 6. ZeRO-1 + 통신 스트림 (`llmc/zero.cuh`)
`ncclGroupStart/End` 로 여러 텐서를 NCCL 커널 1개로, `ncclAvg` ReduceScatter, 전용 `nccl_stream` + `cudaStreamWaitEvent` 로 계산과 겹침.

### 7. 결정적 축소, 이상치 건너뛰기, MFU
- 기울기 노름: 블록별 부분합 → 블록 1개 최종합(`global_sum_deterministic`).
- `-sl/-sg`: 손실·노름 z-score 초과 시 갱신 생략(`outlier_detector.h`).
- `mfu.h`: GPU별 이론 FLOPS 표로 MFU 출력.

### 8. cuBLASLt 에필로그 (`llmc/matmul.cuh`)
bias·GELU를 GEMM 에필로그에. 기본 `gelu_fusion=0`(꺼짐).

## 검증·측정
- `test_gpt2.cu`: PyTorch `train_gpt2.py` 가 쓴 debug state로 로짓·손실·10스텝 손실 대조.
- `dev/cuda/*.cu`: 커널 버전별 CPU 참조 대조 + 블록 크기 스윕 시간.

## 반면교사
- 제자리 덮어쓰기 커널의 동기화 누락(위 3).
- OOM이면 managed memory 폴백 — 느려진 원인을 놓치기 쉬움(로그 `memory_status` 확인).

## 출처
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/zero.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/matmul.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/layernorm.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/mfu.h
