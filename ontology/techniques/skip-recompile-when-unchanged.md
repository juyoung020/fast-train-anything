# Skip per-episode MJCF recompilation when the model is unchanged (recompile_mjcf_every_episode=False) (`skip-recompile-when-unchanged`)

- Category: `training-loop`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Skip per-episode MJCF recompile when the model is unchanged (recompile_mjcf_every_episode=False)

## Cases

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- Evidence: [dm_control/composer/environment.py · Environment.__init__ (recompile_mjcf_every_episode), _recompile_physics](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py)
- Use in training: For envs with costly resets, reset only state and skip model rebuild when structure is unchanged
- Pitfalls: Default True; must not be False when model randomization (shape changes) is used

```
recompile_mjcf_every_episode: If True will recompile the mjcf model
  between episodes. ... This allows a speedup if no changes are made to the model.
```

