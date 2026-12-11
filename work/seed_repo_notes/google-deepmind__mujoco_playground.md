# google-deepmind/mujoco_playground

- 분야: 로봇 환경·RL 과제·sim2real 워크플로 모음 (MuJoCo/MJX/Warp 위)
- 라이선스: Apache-2.0, 별 2,389

## 속도 관련
- 공개 처리량 표는 확인 못 함
- `mujoco_playground/_src/benchmark.py`: **물리 SPS와 env SPS를 따로 재서 "framework overhead %"를 계산** → 물리 바깥(관측·보상·래퍼) 비용을 숫자로 드러냄

## 그 밖
- SO-101 텔레옵·시스템 식별·sim2real 예제 (사용자 SO-101 팔과 같은 기종)
- 원래 RSS 2025 JAX/MJX/Brax 환경은 `rss2025`로 이동, `playground==0.2.0` 이후 PyPI에 안 올림
