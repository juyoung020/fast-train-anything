# mit-han-lab/smoothquant

## 개요
W8A8(가중치·활성 모두 INT8) LLM 양자화 SmoothQuant 의 참조 구현. 활성은 특정 채널에 큰 이상치가 체계적으로 몰려 양자화가 어렵고 가중치는 쉽다는 관찰에서, Y = (X·diag(s)⁻¹)(diag(s)·W) 동등 변환으로 난이도를 옮긴다. s 는 앞 LayerNorm 가중치에 접어 실행 비용이 없다. 2024-07 이후 사실상 동결된 연구 코드지만 이후 거의 모든 도구(llm-compressor, ModelOpt, neural-compressor)가 이 식을 그대로 쓴다.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 최대 1.56배, 메모리 2배 절감 | README.md | FasterTransformer 통합 |
| FP16 대비 GPU 절반으로 서빙(OPT-175B 8→4장) | README.md | FasterTransformer |

## 기법
### 1. 이상치 이전 (`smooth_ln_fcs`)
```python
scales = act_scales.pow(alpha) / weight_scales.pow(1 - alpha)
ln.weight.div_(scales); ln.bias.div_(scales)
fc.weight.mul_(scales.view(1, -1))
```
- q/k/v 처럼 같은 LN 을 공유하는 Linear 는 가중치 max 의 최대를 공동으로.
- Llama 계열은 RMSNorm(편향 없음) 판 `smooth_ln_fcs_llama_like`.
- α: 모델별(README 표). 0.5 기본, 이상치 심하면 0.8 등.

### 2. 양자화 입도 (`fake_quant.py`)
활성 토큰별 absmax, 가중치 출력채널별 absmax → INT8 GEMM 결과에 행 스케일 x 열 스케일만 곱하면 복원(에필로그 융합 용이). per-tensor 정적 스케일과 비교 가능.

### 3. 보정 (`calibration.py`)
모든 Linear 에 forward hook, 512 샘플에 걸쳐 채널별 max|X| 누적.

## 학습에 쓰는 법
- 정책·가치망 INT8 배포: 보정 롤아웃으로 max|X| 를 모아 앞 정규화층에 접어 넣고 W8A8.
- 학습 중 저정밀(FP8) 에서도 같은 원리(이상치 채널 스케일 이전)가 회전·스무딩 기법의 출발점.

## 검증·측정
WikiText2 혼잡도 표. 실측 속도는 TensorRT-LLM 구현으로 재라고 README 가 권함.

## 반면교사
LLM.int8() 는 정확도는 지키지만 FP16 보다 느림 — 양자화는 "정수 GEMM 이 실제로 도는가"를 함께 봐야 한다.

## 출처
- https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py
- https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py
- https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py
