# 모델·FCS 채널별 실행 주기(rate, execrate)로 N 프레임마다만 실행 (`multirate-model-scheduling`)

- 분류: `divergence`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- 근거: [src/models/FGModel.cpp · FGModel::Run (rate, exe_ctr)](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGModel.cpp), [src/models/FGFCS.cpp · channel execrate / ChannelRate](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGFCS.cpp)
- 학습에 쓰는 법: 느린 하위시스템(엔진 열역학·대기)을 낮은 주기로 — 배치 GPU 에선 프레임 번호 기반 마스크로 워프 균일 유지
- 함정: GPU 이식 시 개체마다 위상이 같아야 분기 발산이 없음(전체 같은 프레임 카운터 쓰면 균일)

```
if (rate == 1) return !enabled; // Fast exit if nothing to do
if (exe_ctr >= rate) exe_ctr = 0;
if (exe_ctr++ == 1) return !enabled;
return true;
```

