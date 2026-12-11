# 장치 목록과 NPU 코어 묶음(NPU_ALL, NPU_0, NPU_01 …)을 모델(엔진)별로 지정해 여러 모델을 코어에 나눠 배치 (`accelerator-core-binding`)

- 분류: `multi-device`
- 병목: `load-imbalance`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- 근거: [lib/include/dxrt/inference_option.h · InferenceOption::BOUND_OPTION / devices](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h)
- 학습에 쓰는 법: 정책·인식 모델 여러 개를 보드에서 돌릴 때 코어를 모델별로 나눠 큐 경합 제거
- 함정: 두 모델이 모두 NPU_ALL 이면 코어를 놓고 경쟁 — 지연 민감 모델은 전용 코어로 고정

```
enum BOUND_OPTION { NPU_ALL = 0, NPU_0, NPU_1, NPU_2, NPU_01, NPU_12, NPU_02 };
std::vector<int> devices = {};   // 비면 모든 장치
uint32_t boundOption = BOUND_OPTION::NPU_ALL;
```

