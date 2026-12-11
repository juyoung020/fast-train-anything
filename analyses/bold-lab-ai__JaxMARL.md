# bold-lab-ai/JaxMARL — JAX 다중 에이전트 환경·기준선

## 개요
MPE·SMAX·Overcooked·Hanabi·MABrax 등 + IPPO/MAPPO/QMIX(baselines/). 저장소 안 처리량 수치 없음.

## 기법
1. **pairwise-vmap-masked-forces** — [simple.py](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py) 이중 vmap n×n, `skip = idx_b <= idx_a` select, softplus(logaddexp) 침투력. 절반 낭비·select NaN 주의.
2. **fixed-step-integration** — 고정 dt, 감쇠·최대속도 select 클램프.

## 반면교사
주석 "BUG" 표기 잔존. select는 양쪽 계산 → 0/0 NaN 기울기 위험.

## 출처
- https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py
