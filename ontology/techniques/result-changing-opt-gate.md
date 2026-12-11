# 최적화를 결과 보존형/결과 변경형으로 나누고 변경형은 정확도 지표·수렴 기준 run·물리 한계로 판정 (`result-changing-opt-gate`)

- 분류: `measurement`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 3개

다른 이름: 결과 변경형 최적화는 정확도로 판정 / 두 빌드 결과를 피크 대비 dBc 로 비교하는 정밀도 A/B / 최적화를 결과 보존형/결과 변경형으로 나누고 변경형은 정확도 지표·수렴 기준 run·물리 한계로 판정

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [benchmarks/_out/native_backend.md · max abs difference](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/_out/native_backend.md)
- 학습에 쓰는 법: 속도 표에 두 구현의 최대 절대 차이 열을 함께 둬 틀린 빠른 결과가 승리로 보고되지 않게.

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Choose an accuracy metric](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 하위스텝·반복 축소는 정책 성능/추적 오차로 검증한 뒤에만 채택.
- 함정: 기준 run 은 하위스텝·반복을 지표가 수렴할 때까지 늘려 만듦

```
Result-preserving: CUDA graph capture, removing host synchronizations, and disabling debug checks
Result-changing: fewer substeps or solver iterations, less frequent collision detection, and simpler geometry
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/precision_ab.py · capture / compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/precision_ab.py)
- 학습에 쓰는 법: 정밀도를 낮추는 최적화는 같은 장면 결과를 저장해 피크 대비 오차로 판정
- 함정: 노트북 GPU 벽시계는 빌드 사이 수 % 흔들림 — 그보다 큰 차이만 의미(파일 주석)

