# MichaelTMatthews/Craftax — JAX 오픈엔디드 환경

## 개요
Crafter 확장판을 순수 JAX로. gymnax 인터페이스, 심볼릭·픽셀 관측, 자동 리셋 유무 두 변형.

## 기법
1. **pad-dynamic-slice-view** — [renderer.py](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py): 지도를 MAX_OBS_DIM+2만큼 패딩 후 `dynamic_slice`로 시야 추출, `one_hot`.
2. **scan-over-classes-mask-composite** — 픽셀 렌더를 블록 종류별 마스크×텍스처 scan 누적. 학습엔 심볼릭이 싸다.
3. **StaticEnvParams/EnvParams 분리** — [craftax_symbolic_env.py](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py).
4. **NoAutoReset 변형** — 무거운 world_gen을 트레이너가 리셋 풀로 관리하게.

## 반면교사
README: 첫 렌더 컴파일 약 30초, 첫 행동 약 20초.

## 출처
- https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py
- https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py
