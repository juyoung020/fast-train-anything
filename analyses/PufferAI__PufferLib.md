# PufferAI/PufferLib (5.0) — C/CUDA 단일 소스 RL 트레이너

## 개요
5.0 브랜치는 파이썬 트레이너를 C/CUDA로 갈아엎었다. `src/pufferl.cu`(롤아웃·벡터 env·그래프), `src/algo.cu`(minGRU 정책·PPO 손실·GAE·Muon), `ocean/<env>/<env>.h|.cu`(C 또는 CUDA 환경). 환경 API는 `puf_init/reset/step` 네 함수이며, CUDA 빌드에서 `Env*`는 장치 배치 시작 주소다.

## 속도 주장
README에 수치 없음(문서는 puffer.ai). 저장소 안에는 벤치 하네스만(tests/bench_*.cu).

## 기법
1. **CUDA Graph로 지평선 전체**: GPU env면 `for t<H { forward; puf_step }`를 한 번 녹화해 매 롤아웃 `cudaGraphLaunch` 1회([pufferl.cu](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu) rollout_start). CPU env는 정책 한 스텝만 그래프.
2. **coop-lanes-obs-write**: 브레이크아웃 CUDA env는 env당 8스레드, lane 0만 물리·frameskip, `__syncwarp()` 뒤 8 lane이 관측을 나눠 coalesced 기록([breakout.cu](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu)). early return 금지 주석.
3. **gae-thread-per-row-vector-io**: `puff_advantage`는 행당 스레드 1개 역방향 루프, 16바이트(`float4`/`uint4` = bf16×8) 로드·저장, 세그먼트 언롤([algo.cu](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)).
```cpp
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);
float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
```
4. **bf16-obs-storage**: 관측은 항상 bf16. CPU 쪽은 AVX2 `_mm256_srli_epi32` + `_mm_packus_epi32`로 8개씩 절단 변환([pufferenv.h](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferenv.h)).
5. **pinned-host-staging**: CPU env 버퍼를 `cudaHostAlloc`으로 고정.
6. **double-buffered-sampling**: 버퍼마다 pthread, 버퍼 안 env는 `omp parallel for schedule(static)`.
7. **side-streams**: dW GEMM을 보조 스트림 + 이벤트로 dX와 겹침.
8. **deterministic-tree-reduce**: 공유메모리 트리 축소, PPO 손실은 partials→단일 블록 reduce.
9. **mingru-fused-scan**: 게이트·하이웨이·리셋 융합 스캔, 학습 스캔이 롤아웃 저장 정밀도로 상태를 반올림해 logprob 일치 유지.

## 검증·측정
- `tests/test_c_advantage.cu`, `tests/craftax_parity.py`(원본 대조), `tests/profile_kernels.cu`·`bench_*.cu`.
- 롤아웃 내부 cudaEvent로 model/copy/env 분리 측정, 그래프 녹화 시간은 SPS에서 제외.

## 반면교사·주의
- 스타일 가이드(SKILL_ISSUES.md): 모든 메모리는 init에서 사전 할당, 런타임 할당은 드물게 — 성능 측면에서 그대로 쓸 만한 원칙.

## 출처
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferenv.h
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu
