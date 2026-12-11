# 같은 비동기 API 로 Slurm 클러스터 제출 (`slurm-async-submission`)

- 분류: `scheduling-batching`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- 근거: [src/foamlib/_cases/slurm.py · AsyncSlurmFoamCase](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_cases/slurm.py)
- 학습에 쓰는 법: 로컬과 클러스터 실행을 같은 코드로 바꿔 스윕 규모를 키운다.

