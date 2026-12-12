# 작은 LP(제약 NC, 변수 NV가 컴파일 상수)를 스레드블록 하나의 공유메모리에 올려 아핀 스케일링 내부점법 고정 5회 + cuSolverDx posv·cu… (`single-block-lp-solver-in-smem`)

- 분류: `linear-algebra`
- 병목: `host-sync`, `latency-bound`, `launch-overhead`
- 사용 저장소: 1개

다른 이름: 작은 LP(제약 NC, 변수 NV가 컴파일 상수)를 스레드블록 하나의 공유메모리에 올려 아핀 스케일링 내부점법 고정 5회 + cuSolverDx posv·cuBLASDx GEMM 으로 푼다

## 사례

### [deepseek-ai/LPLB](../../analyses/deepseek-ai__LPLB.md)

- 근거: [lplb/resources/csrc-tmpl/minilp.cu · kernel_solve, smem_variables, gaussian_elimination_solve, matmulNT](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/resources/csrc-tmpl/minilp.cu)
- 효과: claim: 노드 내 풀이 약 100 µs; source: README.md; conditions: Cube8P2E, Hopper
- 학습에 쓰는 법: 매 스텝 작은 최적화 문제(배분·스케줄)를 호스트로 돌리지 않고 GPU 블록 하나에서 풀어 호스트 동기화를 없앤다. 문제 크기를 컴파일 상수로 만들어 공유메모리에 통째로 올리는 것이 요령.
- 함정: 고정 5회 반복 — 수렴 판정(d_max<0.1 등)을 못 넘으면 avail_flag=false 로 원래 배정을 쓴다.
- 함정: 토큰 수만 균형 — grouped GEMM 시간의 비선형성은 무시(README 한계).
- 함정: 극단적 전역 불균형에서는 EPLB보다 나쁠 수 있다.

```
constexpr int NC = GROUP_SIZE + GROUP_SIZE * DUP_PER_RANK;
constexpr int NV = GROUP_SIZE * DUP_PER_RANK * 2 + GROUP_SIZE + 2;
struct smem_variables { float a[NC][NV]; float ax2a[NC][NC]; float x[NV]; ... };
for (int step = 0; step < 5; step++) {
  matmulNT<NC, NC, NV>(ax2[0], a[0], ax2a[0]);
  ... alpha = 0.999 / d_max; x[j] *= 1 - alpha * d[j];
```

