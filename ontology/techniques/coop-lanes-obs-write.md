# 시뮬은 lane 0 이 하고 관측 쓰기는 env 당 8 lane 이 나눠 coalesced 기록 (`coop-lanes-obs-write`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [ocean/breakout/breakout.cu · gpu_breakout_step_kernel (BREAKOUT_THREADS_PER_ENV 8, __syncwarp)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu)
- 학습에 쓰는 법: thread-per-entity 시뮬에서 관측 벡터가 길면 쓰기 단계만 여러 lane 으로 펼쳐 메모리 트랜잭션을 합친다
- 함정: __syncwarp 앞에서 early return 금지(부분 워프 교착) — active 플래그로 처리

```
if (active && lane == 0) { ... gpu_breakout_step_frame(env, action, &reward, &terminal); }
// Reconv + visibility: other lanes must see lane-0's stores before reading state.
__syncwarp();
if (active) gpu_breakout_compute_observations_coop(&envs[idx], observations + idx*OBS_SIZE, lane, 8);
```

