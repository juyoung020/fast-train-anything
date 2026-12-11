# dunnolab/xland-minigrid — JAX 메타 RL 격자 환경

## 개요
XLand 식 규칙·목표 조합 과제를 JAX로. README: 단일 GPU에서 2^16 env, 초당 수백만 스텝(정성).

## 기법
1. **encoded-task-switch** — [rules.py](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/rules.py): 규칙 = 정수 배열, `lax.switch` 디코딩을 scan. 저자 주석: vmap 하에서 모든 규칙을 평가해 매우 비싸다.
2. **pregenerated-task-bank** — [benchmarks.py](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/benchmarks.py): 수백만 과제를 bz2 pickle로 미리 생성.
3. **measure-warmup-batch-sync** — [benchmark_xland.py](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/scripts/benchmark_xland.py): 컴파일 분리 + block_until_ready + timeit.repeat.
4. **pad-dynamic-slice-view** — 시야 slice + 가시성 마스크(이중 scan, 순차라 비쌈).

## 출처
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/rules.py
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/benchmarks.py
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/observation.py
- https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/scripts/benchmark_xland.py
