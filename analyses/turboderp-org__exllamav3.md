# turboderp-org/exllamav3 — 소비자 GPU 양자화 추론

## 개요
exllamav2 후속. EXL3 = QTIP(트렐리스 코드 양자화) 간소화판. 변환은 헤시안을 즉석 계산하고 융합 Viterbi 커널로 한 번에(README). 커널 수준 요령이 극단적으로 촘촘하다.

## 기법
1. **계산형 코드북** (`quant/codebook.cuh`): 인덱스에 상수를 곱해 해시 → `lop3.b32 x, 0x8fff8fff, 0x3b603b60, 0x6a` 한 명령으로 fp16 비트 패턴 두 개를 만들고 더함(cb0/cb1), 또는 dp4a(x, 0x01010101, 0x6400) 로 바이트 합을 fp16 가수에 꽂아 hfma 로 스케일(cb2). 표 조회가 없어 공유메모리·L1 압박이 없다.
2. **세대별 명령 재측정**: sm_86 강제 MAD 는 옛 nvcc 에서 빨랐으나 CUDA 13.2 에선 ~4% 느림 → 훅으로 남김. vabsdiff4 는 Blackwell 에서 에뮬레이션 → dp4a.
3. **KV 양자화** (`cache/q_cache_kernels.cuh`): 워프가 32개×4 그룹, 레지스터 안 H4 + 서브그룹 셔플 H8 아다마르, 1/sqrt(32) 스케일, 중점 격자, 비트 평면 패킹.
4. **Gumbel-max 융합 샘플링** (`generator/sampling_fused.cu`): softmax 없이 min-P·온도·표본을 한 번에. 동점 최저 인덱스로 결정성. top-K/top-P 는 히스토그램 선택(mode 3).
5. **그래프 인자 패치** (`graph.cu`): record_param 으로 바뀔 인자 위치를 기록, launch 때 memcmp 로 바뀐 노드만 갱신. ROCm 에선 기본 끔.

## 학습에 쓰는 법
- 이산 행동 RL 샘플링 = Gumbel-max 한 커널. 스텝 루프 그래프는 포인터만 패치.

## 반면교사
- asm 우회는 컴파일러가 바뀌면 손해가 될 수 있다 — 버전마다 재측정.

## 출처
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/quant/codebook.cuh
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/cache/q_cache_kernels.cuh
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/sampling_fused.cu
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/gumbel.cu
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/graph.cu
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/README.md
