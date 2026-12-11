# 전역 변수(최종 시간 T)를 단계마다 복제하고 T_{k+1}=T_k 등식으로 묶기 (`replicate-global-parameter-per-stage`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- 근거: [fatrop_nlpsol.py · g.append(T[k+1]-T[k]); equality += [True]](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py), [fatrop_opti.py · opti.subject_to(T[k+1]==T[k])](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_opti.py)
- 학습에 쓰는 법: 시간최적 기동·전역 파라미터(질량, 공력 배율)가 있는 궤적 최적화를 구조 솔버에 넣을 때 상태로 승격·복제해 블록 띠 구조를 지킨다.
- 함정: 전역 변수 하나가 모든 단계에 결합되면 KKT 행렬이 띠 구조를 잃어 단계별 분해가 안 된다

```
g.append(X[k+1]-F(X[k],U[k],T[k]/N))   # 다중 사격 연결
g.append(T[k+1]-T[k])                  # 시간 변수 복제
equality += [True]
```

