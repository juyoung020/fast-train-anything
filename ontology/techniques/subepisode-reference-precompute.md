# 기준 신호를 하위 에피소드 길이만큼 한꺼번에 생성해 두고 스텝마다 인덱스로 읽음 (`subepisode-reference-precompute`)

- 분류: `training-loop`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- 근거: [src/gym_electric_motor/reference_generators/subepisoded_reference_generator.py · SubepisodedReferenceGenerator.get_reference_observation / _reset_reference](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/reference_generators/subepisoded_reference_generator.py)
- 학습에 쓰는 법: 목표 궤적·명령 신호를 리셋 때 배열로 미리 만들고 스텝에선 조회만

```
if self._k >= self._current_episode_length:
    self._current_episode_length = int(self._get_current_value(self._episode_len_range))
    self._reset_reference()
self._reference_value = self._reference[self._k]
```

