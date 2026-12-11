# Cornell-RelaxML/quip-sharp

## 개요
QuIP#: 2~4비트 가중치 전용 PTQ. (1) 무작위 아다마르 변환(RHT)으로 비일관성 처리, (2) E8 격자 기반 8차원 벡터 코드북(E8P), (3) 양자화 중 미세조정. 추론용 전용 GEMV 커널과 CUDA Graph 래퍼 포함. 개발 중단(후속 QTIP).

## 속도 주장
| 방법 | 2-7B | 2-70B | 출처 |
|---|---|---|---|
| FP16 | 57.7 tok/s | OOM | README.md (RTX 6000 Ada) |
| AQLM 2비트 | 81.1 | 8.72 | 〃 |
| QuIP# 2비트 | 176 | 21.9 | 〃 |

## 기법
### 1. RHT 비일관성 (`lib/algo/quip.py`)
`W ← H_m diag(SV) W diag(SU) H_nᵀ`, H 도 같이. 무작위 부호 + 아다마르는 O(n log n). 선택적으로 diag(H)/diag(WᵀW) 4제곱근 재스케일.

### 2. E8P 코드북 디코드 (`quiptools_e8p_gemv.cu`)
- 8차원 벡터 하나 = 16비트 코드: 하위 8비트 → 절댓값 테이블 256개(각 항목은 니블 8개를 uint32 하나에 패킹), 상위 비트 → 부호 7개 + 패리티(XOR 접기로 계산).
```cpp
s = s ^ (s >> 4); s = s ^ (s >> 8); s = s ^ (s >> 16);   // 패리티
x = codebook_abs[(a >> 0) & 255];
x = x ^ ((s & 0x11111111) * 14);                          // 부호
w00 = add_as_half2(mask_lop3(x << 4, XMASK, WMASK), o);   // 니블 → half2 (매직 지수)
```
- 테이블이 1KB 라 캐시 상주. 풀린 half2 를 곧장 `mma.sync.m16n8k16` 입력으로.
- 주석 처리된 cp.async 이중 버퍼 흔적 — 시도했지만 직접 로드가 나았던 것으로 보임(추정).

### 3. BlockLDLQ + 미세조정
Hessian LDL 블록 분해로 벡터 단위 오차 보정(GPTQ 동등). 이후 부호 벡터·스케일 등 연속 파라미터를 층 단위·종단으로 미세조정. Hessian 은 FP64 누적.

### 4. CUDA Graph 래퍼 (`lib/utils/graph_wrapper.py`)
첫 호출 때 측면 스트림에서 워밍업 → `torch.cuda.graph` 로 녹화 → 이후 정적 입력에 복사 후 재생.

## 학습에 쓰는 법
- 극저비트 배포: 스칼라 INT2 보다 격자 벡터 코드북이 같은 비트에서 오차가 작고, 테이블이 작으면 디코드도 빠름.
- 작은 정책망 롤아웃 추론은 클래스 래퍼로 CUDA Graph.

## 반면교사
- 큰 코드북(2^16 항목)은 디코드 때 캐시를 못 타 느리다(AQLM 대비 2배 이상 차이가 README 표).
- 편집기 스왑 파일·egg-info 커밋.

## 출처
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quiptools/quiptools_e8p_gemv.cu
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/graph_wrapper.py
