# StaticCapture 가 autocast(fp16/bf16)+GradScaler 를 그래프 안에 포함, 모델 meta 로 AMP 지원 여부 판정 (`low-precision-training`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- 근거: [physicsnemo/utils/capture.py · _StaticCapture._amp_forward](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/utils/capture.py)
- 학습에 쓰는 법: 대리모델 학습을 혼합 정밀도로
- 함정: fp16 은 GradScaler 필요, bf16 은 불필요

