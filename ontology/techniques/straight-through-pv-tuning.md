# PV-tuning — 연속 파라미터(코드북·스케일)는 역전파, 이산 코드는 역양자화 가중치의 갱신 방향으로 빔서치 재할당(직선 통과 추정과 혼합 가능) (`straight-through-pv-tuning`)

- 분류: `quantization`
- 병목: `correctness-risk`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- 근거: [src/pv_optimizer.py · StraightThroughAdamW](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/pv_optimizer.py)
- 학습에 쓰는 법: 이산 변수(양자화 코드·이산 구조)를 학습에 넣을 때 연속·이산을 교대로 최적화하는 틀
- 함정: delta_decay 1 은 직접 최적화, 0 은 표준 직선 통과(STE) — 중간값으로 혼합

```
class ParameterRole(Enum):
    QUANTIZED_PARAMETER = auto()
    QUANTIZED_REPRESENTATION_PARAMETER = auto()  # codebooks or scales
    NON_QUANTIZED_PARAMETER = auto()
```

