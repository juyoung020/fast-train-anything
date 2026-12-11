# linkedin/Liger-Kernel 분석

## 개요
LLM 학습용 Triton 커널. HF 모델에 한 줄로 패치. 핵심은 융합·제자리 갱신·청크 처리. 읽은 커밋 `48edc70`.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 다중 GPU 처리량 +20%, 메모리 -60% | README.md |
| LLaMA3-8B 4×A100 FSDP ~20% 빠름, 메모리 -40% | README.md |
| 사후학습 손실 메모리 최대 -80% | README.md |

## 기법
1. **청크 FLCE** (`ops/fused_linear_cross_entropy.py`) — `chunk_size = next_pow2(BT / ceil(V/(c·H)))`. 청크 로짓만 만들어 CE 커널이 그 자리에 기울기를 쓰고, 곧바로 `grad_input` 청크와 `grad_weight += g^T x`(FP32, addmm) 계산. B·T·V 로짓을 한 번도 전부 만들지 않음.
2. **순방향에서 기울기** — 역전파는 grad_output 곱만, 1.0 이면 생략.
3. **온라인 softmax CE** — 2 로드 + 1 스토어, exp2·LOG2_E, int64 오프셋(오버플로 방지).
4. **정규화·활성화 융합** — rstd 만 저장, Llama/Gemma 캐스팅 모드를 constexpr 로. Blackwell 에선 넓은 행을 1024 열 타일 2D 그리드로(occupancy).
5. **SM 수 부분합** — RMSNorm dW 를 SM 개 부분합 후 합산(atomic 없음).

## 검증·측정
- `test/transformers`: 참조와 dtype 별 허용오차 대조, `test/convergence`: 학습 곡선 일치.
- 벤치: forward/backward/full × 속도·피크 메모리, 기준선을 테스트 참조에서 재사용.

## 반면교사
- H100 튜닝 블록이 B200 에서 occupancy 부족.
- 제자리 기울기는 호출자 텐서를 덮어씀 — 분기로 보호.

## 학습에 쓰는 법
큰 출력층(행동·어휘)의 손실은 청크 + 순방향 기울기, 정규화·활성화는 융합, 파라미터 기울기 리덕션은 SM 수 부분합.

## 출처
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_linear_cross_entropy.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/cross_entropy.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/swiglu.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/benchmark/BENCHMARK_GUIDELINES.md
