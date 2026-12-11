# pytorch/ao (torchao)

## 개요
PyTorch 공식 양자화·저정밀 학습 라이브러리. 텐서 서브클래스 + torch.compile 로 모델 코드 수정 없이 FP8/MX/INT4 학습·추론, QAT, 저비트 옵티마이저, CPU 오프로드 옵티마이저, 2:4 희소를 붙인다.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| Llama-3.1-70B FP8 사전학습 1.5배 | README.md | |
| 행별 FP8 1.34~1.43배 | README.md | 2k H100 |
| MXFP8 1.28배 | README.md | B200 클러스터 |
| INT4 추론 1.89배, 메모리 58% 절감 | README.md | Llama-3-8B |
| 2:4 희소 추론 1.1배·학습 1.3배 | README.md | SAM·ViT |
| 8비트 Adam: 12.23 → 8.33 GB | torchao/optim/README.md | ViT-H, 4070Ti SUPER |
| CPU 오프로드: 9.82 → 5.24 GB, 1.27 → 1.52 s/step | torchao/optim/README.md | ViT giant 1.1B |

## 기법
### 1. FP8 학습 레시피 (`float8/config.py`)
TENSORWISE(cuBLAS) / ROWWISE(CUTLASS) / ROWWISE_WITH_GW_HP(가중치 기울기만 고정밀). 스케일 2의 거듭제곱 반올림, 내부 차원 패딩 옵션.

### 2. FSDP2 FP8 all-gather (`float8/fsdp_utils.py`)
가중치를 FP8 로 캐스팅 후 all-gather → 통신량 절반. amax 는 `_foreach_norm(inf)` + `stack` + clamp(DTensor) 로 all-reduce 1회. 1/x 는 float64 로 올려 compile/eager 수치 일치.

### 3. 저비트 옵티마이저 (`optim/`)
1·2차 모멘트를 블록 스케일 + 동적 코드표(qmap) 8비트/4비트/FP8 로. `single_param_adam` 을 `torch.compile(fullgraph=True, dynamic=False)` — FP32 로 풀어 `lerp` 후 재양자화가 한 커널로 융합.

### 4. BF16 확률적 반올림 (`optim/quant_utils.py::_fp32_to_bf16_sr`)
하위 16비트를 균등 난수와 비교해 올림/버림 — FP32 마스터 가중치 없이 순수 BF16 학습.

### 5. CPU 오프로드 옵티마이저 (`optim/cpu_offload.py`)
역전파 hook 마다 측면 스트림에서 기울기를 핀 메모리로 `non_blocking` 복사 + 이벤트 기록 → 역전파 계산과 D2H 가 겹침. step 은 이벤트 순서대로 CPU 갱신 후 H2D. DeepSpeed ZeRO-Offload(미튜닝) 대비 2배 빠름.

### 6. QAT (`quantization/qat`)
그룹별 가중치·토큰별 활성 가짜 양자화 + 직선 통과.

### 7. 커널
- 2:4 희소 FP8 CUTLASS sm9x GEMM + 희소 압축 변환.
- MoE: 가변 길이 그룹별 행 스케일을 (행 블록 x 그룹) 2D 그리드 Triton 커널 하나로, autotune, `register_fake` 로 compile 추적.

## 학습에 쓰는 법
- 소비자 GPU 에서 큰 정책·가치망: 8/4비트 옵티마이저 상태 + CPU 오프로드(역전파와 D2H 겹치기).
- 순수 BF16 + 확률적 반올림으로 FP32 마스터 제거.
- 배포 저비트 정책은 끝 구간 QAT.
- 가변 길이 묶음 통계는 그룹 축을 그리드로 한 커널 1회.

## 검증·측정
`test/float8`(SQNR 대조), 루프라인 모델(`benchmarks/float8/float8_roofline.py`), 고정 시드 미세조정 벤치로 메모리·처리량·정확도 동시 보고.

## 반면교사
같은 4비트 알고리즘도 비컴파일 경로(lpmm *)는 처리량이 절반.

## 출처
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/config.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/fsdp_utils.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/adam.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/quant_utils.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/cpu_offload.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/prototype/moe_training/kernels/jagged_float8_scales.py
