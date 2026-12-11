# env마다 같은 모델 상수(링크·DOF 정보)는 env 축 없이 한 벌만 저장, 도메인 랜덤화 때만 배치 (`shared-model-params-unbatched`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/data.py · dofs_info_envs=solver.n_envs_ if options.batch_dofs_info else ()](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py)
- 학습에 쓰는 법: 랜덤화 안 하는 물리 파라미터는 모든 env가 같은 캐시 줄을 읽게

```
I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
```

