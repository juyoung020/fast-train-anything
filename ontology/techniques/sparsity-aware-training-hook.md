# 학습 루프 앞에 sparsity_model(model, optimizer, mode) 한 줄로 NPU 희소 추론용 희소 학습 (`sparsity-aware-training-hook`)

- 분류: `sparsity`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [airockchip/rknn-toolkit2](../../analyses/airockchip__rknn-toolkit2.md)

- 근거: [autosparsity/README.md · sparsity_model](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/autosparsity/README.md)
- 학습에 쓰는 법: 배포 NPU가 희소 가속을 지원하면 학습 단계에서 희소 패턴을 같이 학습
- 함정: 휠 바이너리(cp38 전용) — 내부 희소 패턴은 공개 안 됨

```
from autosparsity.sparsity import sparsity_model
sparsity_model(model, optimizer, mode)
# normal training
```

