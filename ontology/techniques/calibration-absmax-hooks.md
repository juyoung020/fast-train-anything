# max 보정기로 축별 amax 를 배치마다 누적 최대(torch.max)하고 448/amax 로 E4M3 가짜양자화, 단일·축별 CUDA 확장 분기 (`calibration-absmax-hooks`)

- 분류: `quantization`
- 병목: `correctness-risk`, `gpu-idle`, `host-sync`
- 사용 저장소: 2개

다른 이름: forward hook 으로 모든 Linear 입력의 채널별 max|X| 를 보정 데이터 512개에 걸쳐 누적 / max 보정기로 축별 amax 를 배치마다 누적 최대(torch.max)하고 448/amax 로 E4M3 가짜양자화, 단일·축별 CUDA 확장 분기

## 사례

### [NVIDIA/Model-Optimizer](../../analyses/NVIDIA__Model-Optimizer.md)

- 근거: [modelopt/torch/quantization/calib/max.py · MaxCalibrator.collect](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/calib/max.py), [modelopt/torch/quantization/tensor_quant.py · scaled_e4m3_impl](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/tensor_quant.py)
- 학습에 쓰는 법: FP8 학습·QAT 에서 텐서/채널 단위 스케일 보정의 기준 구현, 단 학습 루프에서는 assert 를 빼고 비동기로
- 함정: collect 의 nan/inf/음수 assert 3개가 매번 GPU→CPU 동기화를 일으킴 — 학습 루프 안에서 쓰면 GPU 유휴 발생(보정 전용)
- 함정: 448/amax 가 넘치는 아주 작은 amax 는 0 으로 취급(_FP8_ZERO_AMAX_THRESHOLD)
- 함정: CUDA 확장 빌드 실패 시 조용히 eager 경로로 떨어짐 — 속도 측정 전 확인

```
local_amax = quant_utils.reduce_amax(x, axis=reduce_axis).detach()
assert not torch.any(torch.isnan(local_amax))   # 매 배치 호스트 동기화
self._calib_amax = torch.max(self._calib_amax, local_amax)
...
if amax.numel() == 1: outputs = cuda_ext_fp8.fake_e4m3fy(inputs, amax)
elif amax.squeeze().ndim == 1: outputs = cuda_ext_fp8.fake_e4m3fy_with_axis(inputs, amax.squeeze(), axis)
```

### [mit-han-lab/smoothquant](../../analyses/mit-han-lab__smoothquant.md)

- 근거: [smoothquant/calibration.py · get_act_scales](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py)
- 학습에 쓰는 법: 롤아웃 관측 분포로 보정해야 RL 정책의 저정밀 추론이 안정
- 함정: 보정 데이터가 실제 입력 분포와 다르면 스케일이 틀어짐(기본 pile 검증셋 512개·길이 512)

```
comming_max = torch.max(tensor, dim=0)[0].float().cpu()
act_scales[name] = torch.max(act_scales[name], comming_max)
```

