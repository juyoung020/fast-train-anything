# IST-DASLab/marlin

## 개요
FP16 활성 x INT4(대칭, 그룹 128 또는 열 단위) 가중치 행렬곱 커널 하나. `marlin/marlin_cuda_kernel.cu` 한 파일(약 820줄)에 Ampere 세대의 "모든 자원을 동시에 채우는" 요령이 다 들어 있다. 배치 1에서 끝나는 기존 4비트 커널과 달리 배치 16~32까지 이론 상한(3.87배)을 유지한다. vLLM·GPTQModel·llm-compressor가 쓰는 Marlin 계열의 원본.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| FP16 대비 거의 4배(이론 3.87배), 배치 16~32까지 | README.md | A10, groupsize 128, 그림으로 제시 |
| 기본 클럭 고정 시에도 상대 속도 유지(다른 커널은 하락) | README.md | sustained.png |

## 기법
### 1. lop3 + 매직넘버 역양자화 (`dequant`)
- 병목: 역양자화 명령이 텐서코어 파이프라인을 굶김.
- 구현: int32 하나에서 4개 니블을 꺼내 `0x6400`(FP16 1024) 지수부와 OR → `1024+q` 형태 FP16이 바로 나옴. `-8` 영점과 1024 빼기를 `SUB=0x6408`, `MUL/ADD` 상수에 접어 `hsub2`/`hfma2` 한 번씩으로 끝.
```cpp
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
frag_b[0] = __hsub2(lo, SUB);          // 0x64086408
frag_b[1] = __hfma2(hi, MUL, ADD);     // 위 니블은 16배 위치라 MUL=1/16
```
- 함정: 컴파일러가 LOP3로 못 묶는 경우가 있어 인라인 PTX로 강제.

### 2. 오프라인 재배열 (`Layer.pack`, `_get_perms`)
가중치를 16x16 타일 → mma.m16n8k16 B 조각 순서로 permute, 8개 니블 interleave `[0,2,4,6,1,3,5,7]`. 실행 시 역양자화 결과가 곧바로 FragB 레지스터.

### 3. 메모리 계층
- 가중치: `cp.async.cg ... L2::cache_hint` + `createpolicy.fractional.L2::evict_first` — 한 번 읽고 버릴 데이터가 L2를 더럽히지 않게.
- 활성 A: 거의 항상 L2에서 오고 레지스터에서 여러 번 재사용, 공유메모리는 XOR 스위즐(`transform_a`)로 ldmatrix 뱅크 충돌 0. 변환 주소는 루프가 다 풀려 정적이므로 배열로 미리 계산.
- 4단 cp.async 파이프라인(`STAGES=4`, 96KB 공유메모리) + 공유→레지스터 이중 버퍼, `cp_async_wait<stages-2>`.

### 4. 분할과 축소
- 블록 내: 8워프(SM당 스케줄러 4개 x 2), 같은 출력 타일을 k 방향으로 나눠 계산 후 공유메모리 로그 축소.
- 블록 간: "줄무늬" 분할(Stream-K와 비슷) — SM마다 같은 양의 타일, 열 조각을 넘나듦. 전역 축소는 lock + `ld.global.acquire`/`red.relaxed`로 직렬화하고 출력 버퍼(L2 상주)에 FP16으로 쓰며 FP32로 더함.
- 큰 배치는 batch 64 문제 여러 개를 포인터 재매핑으로 병렬(`max_par`).

### 5. 컴파일 상수
`template<threads, thread_m_blocks, thread_n_blocks, thread_k_blocks, stages, group_blocks>` + `CALL_IF` 로 쓸모 있던 조합만 빌드. 작은 배치는 thread_k=128(분할 우선), 큰 배치는 64.

## 학습에 쓰는 법
- QLoRA·저비트 정책 추론처럼 "가중치 스트리밍이 병목, 활성은 작다" 구조에 그대로 해당.
- 손 커널을 쓸 때 체크리스트: 읽기 1회 데이터 evict_first, 재사용 데이터 L2·레지스터, 정적 주소, 짝수 파이프라인, 줄무늬 분할.

## 검증·측정
- `test.py`: 무작위 INT4 가중치 + 참조 역양자화 matmul 대조, 여러 타일 조합.
- `bench.py`: 반복 사이 sync 없음(발사 비용 숨김), 측정 사이 1초 쉬어 스로틀 회피, GB/s를 실제 바이트(4비트+스케일)로.

## 반면교사
- 배치 1만 재고 "4배"라 하면 실제 서빙(배치 16+)에선 무너지는 커널을 고른다.
- 클럭 고정 지속 성능을 안 재면 부스트 클럭 덕을 본 숫자에 속는다.

## 출처
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/__init__.py
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/bench.py
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/test.py
