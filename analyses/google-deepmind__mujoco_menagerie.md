# google-deepmind/mujoco_menagerie

## Overview
A collection of MuJoCo robot models (data). Some have MJX/GPU variants and patches against the original. relevance: partial.

## Techniques
1. **GPU-friendly model variants** (`aloha/mjx_aloha.patch`): mesh collision off and primitives such as capsules, `maxhullvert=32`, elliptic cones removed, impratio 10→5, condim 6→3, changed gains. Dynamics change, so validation against the variant model is needed.
2. **Atomic cache publication** (`python/src/mujoco_menagerie/_cache.py`): staging → os.replace, `.complete` marker, fcntl lock.

## Verification
`test/model_test.py`: 0 warnings at compile and step time.

## Sources
- https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/aloha/mjx_aloha.patch
- https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/python/src/mujoco_menagerie/_cache.py
- https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/test/model_test.py
