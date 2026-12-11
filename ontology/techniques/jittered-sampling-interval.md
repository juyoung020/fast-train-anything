# 샘플 간격을 지수 분포로 흔들어 주기적 작업과의 에일리어싱 방지, 목표 시각 누적으로 드리프트 보정 (`jittered-sampling-interval`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [benfred/py-spy](../../analyses/benfred__py-spy.md)

- 근거: [src/timer.rs · Timer::next](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/timer.rs)
- 학습에 쓰는 법: 직접 샘플러·주기적 성능 로거를 만들 때 간격에 지터를 넣고 '얼마나 밀렸나'를 함께 기록
- 함정: 고정 주기 샘플링은 학습 루프처럼 주기적인 코드와 위상이 맞으면 특정 함수만 계속 잡거나 놓침

```
let nanos = 1_000_000_000.0 * rand::rng().sample(self.exp);
self.desired += Duration::from_nanos(nanos as u64);
if self.desired > elapsed { std::thread::sleep(self.desired - elapsed); ... }
else { Some(Err(elapsed - self.desired)) }   // 샘플링이 밀림 경고
timeapi::timeBeginPeriod(1);   // Windows 15.6ms 타이머 해상도 → 1ms
```

