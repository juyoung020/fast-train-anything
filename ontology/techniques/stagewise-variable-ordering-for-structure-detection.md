# 결정변수를 단계 순서(X_k, T_k, U_k)로 끼워 넣어 OCP 블록 구조를 자동 감지시키기 (`stagewise-variable-ordering-for-structure-detection`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- 근거: [fatrop_nlpsol.py · for k in range(N+1): x.append(X); x.append(T); x.append(U)](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py), [ipopt_nlpsol.py · x = [T] + X + U (Ipopt 판은 구조 무관 순서)](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/ipopt_nlpsol.py)
- 학습에 쓰는 법: 정책 학습 중 MPC 교사·궤적 최적화로 데이터를 만들 때 변수를 단계 순서로 배치해 구조 활용 솔버(FATROP/acados)를 쓰면 지평선 길이에 선형인 풀이가 된다.
- 함정: Ipopt 판처럼 [T, X0..XN, U0..UN-1] 로 묶어 두면 FATROP 의 Riccati 재귀가 쓸 단계 구조가 드러나지 않는다
- 함정: debug=True 로 감지 실패 행을 파일로 떨궈 debug_fatrop.py 로 기대 블록(A,B,C,D,I)과 실제 희소 패턴을 겹쳐 봐야 원인을 찾는다

```
for k in range(N+1):
    sym = ca.MX.sym("X",nx); x.append(sym)
    sym = ca.MX.sym("T");    x.append(sym)
    if k<N:
        sym = ca.MX.sym("U",nu); x.append(sym)
...
options["structure_detection"] = "auto"
```

