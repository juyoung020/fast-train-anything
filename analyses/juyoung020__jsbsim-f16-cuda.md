# juyoung020/jsbsim-f16-cuda

## 개요
JSBSim 1.3.0 `f16.xml` 전체(FLCS, 공력표, F100-PW-229, 연료 탱크, AB2/AB3 적분)를 CUDA C++ 커널 하나로 옮김. 기체 1대 = 스레드 1개, 120 Hz, 평면지구+자전. 우리 저장소이자 기준점.

## 속도 주장
| 항목 | 값 | 출처 |
|---|---|---|
| 커널 | 2.95 G aircraft-frames/s (262,144기, fp32, RTX 5070 Ti) = 24.6 M 기·초/s | README |
| 대 JSBSim 32 프로세스 | 1,240× | docs/benchmarks.md |
| 대 torch+CUDA graph | 87–227× (배치별) | docs/benchmarks.md |
| torch graph 효과 | 18.9 M → 33.8 M (1.8×) | docs/benchmarks.md |
| end-to-end | SB3 28 프로세스 ≈4,200 → 525,692 env-steps/s (125×) | docs/benchmarks.md |
| 커널 교체 효과 | 이터 19.0 s → 15.6 s, 물리 비중 0.2 % | docs/benchmarks.md |

## 기법
### 커널 구조: `thread-per-entity`, `substeps-in-kernel`, `soa-layout`
```cpp
#pragma unroll 1
for (int k = 0; k < n_sub; ++k) { Pre s; core_pre(c, s, E); core_post(...); }
core_store(c, P, i, N);
```
- 효과: graph 는 런치만 없애고 중간값 왕복은 못 없앰 → 융합 커널이 87–227×. 65,536기부터 포화.

### 코드 생성: `codegen-from-model`, `single-source-dual-precision`, `nvrtc-runtime-cache`
- torch 모듈에서 계수표·상수를 읽어 소스 생성(`lit` 이 dtype 별로 정확한 리터럴), `REAL` 매크로로 fp32/fp64.
- NVRTC CUBIN + SHA1(소스·옵션·CUDA·SM) 캐시, `tmp → os.replace` 원자적 저장.

### 정밀도·표: `fma-control`, `table-interp-search`
- `--fmad=false` → torch 와 상대 5.3e-14. 같은 축 계수는 bracket 인덱스 공유.

### 측정: `amdahl-split-timing`, `measure-warmup-batch-sync`
- Amdahl 식으로 end-to-end 상한. 워밍업, ≥3 s, 재트림 제외, 두 번 중 좋은 값.

## 검증
- `fdm_verify.py`: JSBSim 상태(AB 이력, FLCS 지연 버퍼 9개, 탱크, CG 등 행별)를 복사해 1 프레임 대조. 조종면 오차 0.
- `--negative`: 수직 원심 항 제거 시 ẇ 100배 초과로 실패.
- 교훈: 1프레임 오차 300–2,000배 개선이 60 s 궤적 오차는 20 %만 줄임 → 궤적은 충실도 지표가 아님.

## 반면교사
- 시뮬만 빠르게 해도 학습은 물리 비중만큼만 빨라짐.
- CPU 전용이면 torch CPU 배치(0.86 M)보다 JSBSim 다중 프로세스(2.38 M)가 빠름.

## 출처
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/nvrtc.py
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/benchmarks.md
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/verification.md
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/examples/bench.py
