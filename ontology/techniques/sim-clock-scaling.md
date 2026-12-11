# ClockSpeed 로 시뮬 시계를 벽시계보다 빠르게(ScalableClock), 스텝 시계(SteppableClock)로 고정 dt 진행 (`sim-clock-scaling`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [microsoft/AirSim](../../analyses/microsoft__AirSim.md)

- 근거: [AirLib/include/common/ScalableClock.hpp · ScalableClock::nowNanos / sleep_for](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/common/ScalableClock.hpp), [AirLib/include/common/SteppableClock.hpp · SteppableClock::step](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/common/SteppableClock.hpp), [docs/settings.md · ClockSpeed](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/docs/settings.md)
- 학습에 쓰는 법: 실시간 결합 시뮬로 RL 데이터를 모을 때 시계 배율을 올리되, 고정 dt 스텝 시계(락스텝)를 써야 재현성과 물리 품질이 유지된다.
- 함정: 문서: 시계를 빠르게 하면 충돌 미감지(물체 통과) 등 품질 저하, 느리게 하면 품질 향상
- 함정: 물리 dt 를 벽시계 경과(updateSince)로 정하므로 배율·부하에 따라 dt 가 변함

```
if (offset_ == 0 && scale_ == 1) //optimized normal route
...
return static_cast<TTimePoint>((Utils::getTimeSinceEpochNanos() + offset_) / scale_);
```

