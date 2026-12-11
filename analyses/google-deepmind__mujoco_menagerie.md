# google-deepmind/mujoco_menagerie

## 개요
MuJoCo 로봇 모델 모음(데이터). 일부에 MJX/GPU 변형과 원본 대비 patch. relevance: partial.

## 기법
1. **GPU 친화 모델 변형** (`aloha/mjx_aloha.patch`): 메시 충돌 끄고 캡슐 등 원시도형, `maxhullvert=32`, 타원 원뿔 제거, impratio 10→5, condim 6→3, 게인 변경. 동역학이 달라지므로 변형 모델 기준 검증 필요.
2. **원자적 캐시 게시** (`python/src/mujoco_menagerie/_cache.py`): 스테이징 → os.replace, `.complete` 표식, fcntl 잠금.

## 검증
`test/model_test.py`: 컴파일·스텝 시 warning 0.

## 출처
- https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/aloha/mjx_aloha.patch
- https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/python/src/mujoco_menagerie/_cache.py
- https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/test/model_test.py
