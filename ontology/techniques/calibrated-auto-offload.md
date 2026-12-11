# 원소당·FLOP당 CPU 비용 상수를 보정·디스크 저장하고 크기 임계로 CPU/GPU 자동 배치 (`calibrated-auto-offload`)

- 분류: `scheduling-batching`
- 병목: `launch-overhead`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- 근거: [crates/runmat-accelerate/src/native_auto.rs · ThresholdConfig, DEFAULT_CPU_ELEM_PER_ELEM, refresh_auto_offload_calibration](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/native_auto.rs)
- 학습에 쓰는 법: 개체 수가 적을 때는 CPU, 많을 때 GPU로 시뮬 경로를 자동 선택(작은 배치 GPU 손해 방지)
- 함정: 보정 결과는 장치 식별·버전(CALIBRATION_VERSION)으로 무효화해야 함

```
const DEFAULT_CPU_ELEM_PER_ELEM: f64 = 1.0e-7;
const DEFAULT_CPU_REDUCTION_PER_ELEM: f64 = 1.2e-7;
const DEFAULT_CPU_MATMUL_PER_FLOP: f64 = 2.5e-11;
const SMALL_BATCH_DEFAULT_MIN_ELEMS: usize = 1_048_576;
```

