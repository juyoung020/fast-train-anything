# Jitter sampling intervals exponentially to avoid aliasing with periodic work; correct drift by accumulating target times (`jittered-sampling-interval`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Jitter sample intervals with an exponential distribution to avoid aliasing with periodic work, correct drift by accumulating target times

## Cases

### [benfred/py-spy](../../analyses/benfred__py-spy.md)

- Evidence: [src/timer.rs · Timer::next](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/timer.rs)
- Use in training: When building your own sampler or periodic perf logger, jitter the interval and also record how far it lagged
- Pitfalls: Fixed-period sampling that phase-locks with periodic code like training loops keeps catching or missing specific functions

```
let nanos = 1_000_000_000.0 * rand::rng().sample(self.exp);
self.desired += Duration::from_nanos(nanos as u64);
if self.desired > elapsed { std::thread::sleep(self.desired - elapsed); ... }
else { Some(Err(elapsed - self.desired)) }   // warn that sampling is lagging
timeapi::timeBeginPeriod(1);   // Windows 15.6ms timer resolution -> 1ms
```

