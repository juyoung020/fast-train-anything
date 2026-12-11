# nunchux-ai/nunchaku (SVDQuant)

## 개요
확산 모델용 W4A4/NVFP4 추론 엔진. SVDQuant: W = L1·L2(16비트 저랭크, 이상치 흡수) + 4비트 잔차. 저랭크 가지의 추가 메모리 왕복(57% 지연)을 커널 융합으로 없앤 것이 핵심.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| BF16 대비 8.7배(오프로드 제거 효과), NF4 대비 3배 | README.md | 4090 Laptop 16GB, FLUX 12B, E2E |
| 데스크톱 4090 NF4 대비 3.0배, 노트북 총 10.1배 | README.md | |
| RTX 5090 NVFP4 BF16 대비 3.1배 | README.md | |
| 저랭크 가지 순진 구현 오버헤드 57% | README.md | rank 32 |
| 층별 오프로드로 최소 4GiB | README.md | v0.1.4 |

## 기법
### 1. 융합 원칙
"같은 입력을 쓰는 커널끼리, 같은 출력을 쓰는 커널끼리 묶는다." `quantize_w4a4_fuse_lora_kernel` = 활성 로드 → 저랭크 down 투영(`EpilogueLoraDown`) → 스무딩 + 4비트 양자화(`EpilogueQuantize`). up 투영은 4비트 GEMM 에필로그.

### 2. 에필로그 양자화
`quantize_w4a4_fp4_from_fpsum_warp`: MMA 결과 조각에서 같은 그룹 레인끼리 셔플 최대값 → 스케일 → FP4 패킹 `<< (laneId % 4 * 8)`. 다음 층 입력 형식으로 바로 기록.

### 3. FP4 MMA 마이크로스케일
m16n16k64 FP4 MMA, 스케일은 uint32 당 4x32 묶음 레인 배치.

### 4. 층 단위 오프로드 (`src/Module.h::LayerOffloadHelper`)
계산 스트림에서 i층 계산(로드 완료 이벤트 대기), 로드 스트림에서 i-1층 해제·i+1층 업로드(계산 완료 이벤트 대기). 계산을 먼저 제출해 핀 메모리 아니어도 겹침. WDDM flush 우회. 첫 블록 상주.

### 5. First-Block Cache (`nunchaku/caching/fbcache.py`)
첫 블록 잔차 상대 변화 < 임계값이면 나머지 블록 생략, 캐시 잔차 사용.

## 학습에 쓰는 법
- QLoRA 류(주 경로 4비트 + LoRA 16비트)는 이 융합 원칙이 그대로 적용됨.
- 고정밀 출력 → 메모리 → 재양자화 왕복은 에필로그 양자화로 제거.
- 교사·대형 비평가가 VRAM 보다 크면 두 스트림 층 스트리밍.

## 반면교사
보조 저랭크 가지를 따로 돌리면 57% 손해. 유사도 판정을 파이썬 if 로 쓰면 스텝마다 동기화(추정).

## 출처
- https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh
- https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/Module.h
- https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/caching/fbcache.py
