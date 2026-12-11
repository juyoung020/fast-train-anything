# mathLab/EZyRB

## 개요
비침투 축소모델 라이브러리: Database(파라미터, 스냅숏) → Reduction(POD/AE) → Approximation(RBF/GPR/ANN/선형/KNN) → ReducedOrderModel. 비싼 시뮬을 대리모델로 대체.

## 속도 주장
없음.

## 기법
1. **POD+보간 ROM** — `reducedordermodel.py::fit/predict`, 플러그인(scaler, shift, aggregation).
2. **최적 하드 문턱 랭크** — `POD._truncation`: rank=0 이면 Gavish–Donoho ω(β)·median(s), 0<rank<1 이면 누적 에너지.
3. **무작위 SVD/상관행렬** — `_rsvd`(Halko, subspace_iteration), `_corrm`(스냅숏 법, `save_memory` 루프).
4. **PyCOMPSs 작업 병렬** — `ezyrb/parallel/*` 의 `@task`, `compss_wait_on`.

## 검증·측정
- `test_error`, `kfold_cv_error`, `loo_error`.

## 반면교사
- `save_memory` 상관행렬 이중 파이썬 루프.

## 출처
- https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reduction/pod.py
- https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/pod.py
- https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reducedordermodel.py
