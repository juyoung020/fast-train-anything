# channels_last 메모리 형식 + cudnn.benchmark (환경변수로 켜는 실험 토글) (`channels-last-cudnn-benchmark`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 2개

다른 이름: channels_last + cudnn.benchmark + 모델 fp16(BN 만 fp32) / channels_last 메모리 형식 + cudnn.benchmark (환경변수로 켜는 실험 토글)

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · CifarNet.__init__](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: conv 정책망을 NHWC fp16 으로.

```
for mod in self.modules():
    if isinstance(mod, BatchNorm): mod.float()
    else: mod.half()
```

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (PROF_CHANNELS_LAST, PROF_CUDNN_BENCHMARK)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: CNN 관측 인코더 학습에 channels_last 와 cudnn 자동 탐색을 켠다.
- 함정: 모델과 입력·타깃 모두 같은 memory_format 으로 바꿔야 변환 비용이 안 생긴다.

