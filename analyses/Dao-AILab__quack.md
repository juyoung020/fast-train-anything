# Dao-AILab/quack 분석

## 개요
CuTe DSL(Python) 로 쓴 메모리형 리덕션 커널(RMSNorm·softmax·CE·LayerNorm)과 GEMM+에필로그. 블로그 `media/2025-07-10-membound-sol.md` 가 "메모리형 커널을 정격까지" 의 교과서. 읽은 커밋 `867ed5d`.

## 속도 주장
| 주장 | 조건 |
|---|---|
| softmax 3.01 TB/s = DRAM 정격 89.7% | H100, 16K×131K FP32, 클러스터 4 |
| torch.compile 대비 약 50% 높음(3.01 vs 1.89 TB/s) | 축 262k |
| 4k 이상에서 약 3 TB/s 유지, 65k 이상 모든 기준선보다 빠름 | H100 |

## 기법
1. **128비트 TV 레이아웃 로드** — cp.async GMEM→SMEM→레지스터.
2. **계층형 리덕션** — 스레드 → 워프 셔플(버터플라이) → 블록 smem → 클러스터 DSMEM(`mapa` 로 이웃 주소, `st.async ... mbarrier::complete_tx` 원격 쓰기, mbarrier 대기).
3. **스필 회피** — 큰 행은 레지스터에 다 담지 말고 smem/GMEM 재로드. Liger softmax 는 65k 에서 스필로 3.0→2.0 TB/s.
4. **1 로드 softmax** — Triton 2 로드판은 DRAM 포화여도 유효 처리량 2/3.
5. **유효 대역폭** 으로 평가.

## 반면교사
- 레지스터 과다 → 로컬메모리 스필 → HBM 왕복.
- DRAM 처리량만 보면 중복 로드를 놓친다.

## 학습에 쓰는 법
보상 정규화·로그확률·정규화층 같은 리덕션 커널은 128비트 로드 + 계층 리덕션, 행이 길면 클러스터 DSMEM, 목표 HBM 85~90%.

## 출처
- https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md
- https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/README.md
