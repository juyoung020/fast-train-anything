# pytorch/pytorch — torch.compile (Dynamo + Inductor)

커밋 `b78a024aa67e23c629197d2981bc4aa0121da583` 기준. 저장소 전체가 아니라 `torch/_inductor`, `torch/_dynamo` 핫패스만 읽었다.

## 개요
- Dynamo가 파이썬 바이트코드를 가로채 FX 그래프를 만들고(가드로 재사용 조건 기록), AOTAutograd가 순·역방향을 함께 추적, Inductor가 루프 IR로 낮춰 Triton(GPU)·C++ 벡터화(CPU)·템플릿(GEMM/attention) 커널을 생성한다.
- 학습 고속화 관점의 핵심은 (1) 원소별·축소 연산 자동 융합, (2) 커널 설정 자동 튜닝, (3) CUDA Graph 로 발사 오버헤드 제거, (4) 재컴파일 제어.

## 속도 주장
저장소 코드 안에 공식 수치 주장은 없다(벤치마크는 별도 대시보드).

## 기법

### 1. 절약 바이트 점수 융합 (`fusion-by-saved-bytes`)
- 병목: 원소별 연산마다 HBM 왕복 + 커널 발사.
- 구현: `Scheduler.fuse_nodes_once` 가 `can_fuse`(합법성)와 `score_fusion_memory`(공유 의존 버퍼 크기 합, 같은 버퍼 다른 인덱싱이면 겹침 비율 보너스)로 후보를 정렬해 탐욕 결합.
- 제한: `max_fusion_size=64`, `score_fusion_memory_threshold=10`, 융합 후 고유 입출력 버퍼 수 상한(`fusion_prevent_too_many_reads_and_writes`).
- 학습에 쓰는 법: 관측 정규화·보상 계산·GAE 같은 원소별 사슬을 `torch.compile` 로 감싼다. 직접 짤 때도 "어떤 두 단계가 같은 버퍼를 몇 바이트 공유하나"로 융합 순서를 정한다.

### 2. 측정으로 융합 결정 (`benchmark-gated-fusion`)
`speedup_by_fusion` — `benchmark_fusion` 이 켜지면 융합/비융합 커널을 비동기 컴파일·측정해 빠를 때만 융합. 템플릿 에필로그에 축소를 붙이는 경우는 측정 없이는 거부.

### 3. GEMM 템플릿 에필로그 융합 + L2 스위즐 (`epilogue-fusion`, `tile-swizzle-grouped-ordering`)
`kernel/templates/triton_mm.py.jinja`:
```python
width = GROUP_M * grid_n
group_id = pid // width
group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
pid_m = group_id * GROUP_M + (pid % group_size)
pid_n = (pid % width) // (group_size)
...
# rematerialize rm and rn to save registers
```
- GROUP_M 개의 행 블록을 묶어 같은 B 열 타일을 연속 프로그램이 공유 → L2 적중.
- 누산 루프가 끝난 뒤 인덱스를 다시 계산해 루프 동안 레지스터를 아낀다.
- 스트라이드가 연속일 때만 `tl.max_contiguous(tl.multiple_of(...))` 힌트로 벡터 로드.

### 4. 축소 커널 구조 (`persistent-reduction`, `split-reduction-two-stage`, `reduction-launch-heuristics`)
- 짧은 축소: 행 전체를 한 블록 레지스터에(persistent). `multi_kernel` 로 persistent/루프형을 둘 다 생성해 실측 선택.
- 출력이 적은 긴 축소: 두 단계 분할 또는 협력(블록 간 동기화) 축소.
- 워프 수 공식: INNER 축소면 `r // 128`(스레드당 ≥8원소), 최대 16워프(r≤8192) / 32워프.
- 함정: 분할 축소는 비트 결과가 달라짐. half/bf16 분산은 크기별로 two-step 과 Welford 를 나눔(학습 기울기가 누산 순서에 민감).

### 5. 좌표 하강 자동 튜닝 (`coordinate-descent-autotune`)
휴리스틱 최선 설정에서 한 축씩 이웃값(radius)을 시험, 0.1% 이상 개선만 채택. 결과는 소스 해시+크기 힌트 키로 캐시.

### 6. 패딩 (`pad-strides-to-alignment`)
matmul 차원 패딩(텐서코어), 원소별/축소 텐서 스트라이드를 128바이트로 패딩(워프 최대 트랜잭션). CPU 에선 끔.

### 7. CUDA Graph 트리 (`cuda-graph-capture`)
여러 그래프가 메모리 풀 하나를 공유하고, 그래프 A 다음 B 또는 B' 어느 쪽이든 녹화·재생하며 필요한 메모리는 max(A+B, A+B'). 살아 있는 출력은 추적해 덮어쓰지 않음. 함정: 출력 텐서를 다음 반복까지 붙잡으면 덮어씀.

### 8. 재컴파일 제어 (`static-then-dynamic-recompile`)
처음은 완전 정적, 모양이 흔들려 가드가 실패하면 흔들린 차원만 동적으로 표시해 재컴파일. `recompile_limit=8` 초과 시 조용히 eager.

### 9. 통신-계산 재배치 (`comm-compute-reorder`)
`comms.py` — 집합통신을 앞당기고(raise_comms) wait 를 늦춰(sink_waits) 독립 계산과 겹침, 최대 메모리를 늘리는 순간 이동 중단.

### 10. 버퍼 재사용 (`liveness-buffer-reuse`)
생존 구간(LiveRange)으로 죽은 버퍼 재사용 + 제자리 연산.

### 11. CPU 마이크로커널 (`register-blocked-microkernel`)
`codegen/cpp_micro_gemm.py`: `VectorizedN<ROWS*COLS>` 누산기, A 원소 브로드캐스트 × B 벡터 FMA, k+block_k 앞 B 프리패치. AVX2 블록 후보 (4,24)/(4,16)/(8,8), AVX512·VNNI(`_mm512_dpbusd_epi32`, k 2회 언롤)·AMX(타일 16×32 BF16, int8 역양자화 B 를 L1 버퍼에 캐시).

## 검증·측정
- `test/inductor/` eager 대조, `compiler_bisector.py`(틀린 패스 이분 탐색), `fuzzer.py`(설정 퍼징).
- 자동 튜닝 결과 디스크·원격 캐시.

## 반면교사
- 재컴파일 한도 초과 → 조용한 eager 폴백. `TORCH_LOGS=recompiles,graph_breaks` 로 확인.
- 동률을 개선으로 판정하면 튜너가 순환.

## 출처
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/scheduler.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/triton_heuristics.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/coordinate_descent_tuner.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/kernel/templates/triton_mm.py.jinja
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/cudagraph_trees.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/comms.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/cpp_micro_gemm.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/memory_planning.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_dynamo/config.py
