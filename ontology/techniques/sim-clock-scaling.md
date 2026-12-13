# Run the sim clock faster than wall clock via ClockSpeed (ScalableClock); fixed dt steps via SteppableClock (`sim-clock-scaling`)

- Category: `training-loop`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Make the sim clock faster than wall clock with ClockSpeed (ScalableClock), advance with fixed dt via the stepped clock (SteppableClock)

## Cases

### [microsoft/AirSim](../../analyses/microsoft__AirSim.md)

- Evidence: [AirLib/include/common/ScalableClock.hpp · ScalableClock::nowNanos / sleep_for](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/common/ScalableClock.hpp), [AirLib/include/common/SteppableClock.hpp · SteppableClock::step](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/common/SteppableClock.hpp), [docs/settings.md · ClockSpeed](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/docs/settings.md)
- Use in training: When collecting RL data with a real-time-coupled sim, raise the clock multiplier but use a fixed-dt stepped clock (lockstep) to keep reproducibility and physics quality.
- Pitfalls: Docs: speeding up the clock degrades quality, e.g. missed collision detection (objects pass through), while slowing it improves quality
- Pitfalls: The physics dt is set from wall-clock elapsed time (updateSince), so dt varies with the multiplier and load

```
if (offset_ == 0 && scale_ == 1) //optimized normal route
...
return static_cast<TTimePoint>((Utils::getTimeSinceEpochNanos() + offset_) / scale_);
```

