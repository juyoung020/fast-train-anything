# Generate reference signals for a whole subepisode at once and index them per step (`subepisode-reference-precompute`)

- Category: `training-loop`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Generate the reference signal for the whole sub-episode length at once and read it by index every step

## Cases

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- Evidence: [src/gym_electric_motor/reference_generators/subepisoded_reference_generator.py · SubepisodedReferenceGenerator.get_reference_observation / _reset_reference](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/reference_generators/subepisoded_reference_generator.py)
- Use in training: Prebuild target trajectories and command signals as arrays at reset and only look them up in steps

```
if self._k >= self._current_episode_length:
    self._current_episode_length = int(self._get_current_value(self._episode_len_range))
    self._reset_reference()
self._reference_value = self._reference[self._k]
```

