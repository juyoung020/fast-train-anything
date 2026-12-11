# genfft — 고정 크기 DFT 를 식 DAG 로 만들고 대수 단순화·CSE(해시 기반)·DAG 재귀 분할 스케줄링으로 레지스터 친화적 직선 코드 생성 (`dag-scheduled-codelet-generator`)

- 분류: `codegen`
- 병목: `instruction-throughput`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [FFTW/fftw3](../../analyses/FFTW__fftw3.md)

- 근거: [genfft/algsimp.ml · Algebraic simplifier/elimination of common subexpressions (hashCSE, equalCSE)](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/algsimp.ml), [genfft/schedule.ml · Dag scheduler (recursively partitions the DAG)](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/schedule.ml), [genfft/gen_notw.ml · 비회전(no-twiddle) 코들렛 생성](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/gen_notw.ml)
- 학습에 쓰는 법: 고정 크기 소형 변환(작은 행렬 역행렬, 회전, 고정 스텐실) 을 기호 생성기로 직선 코드화하는 접근의 원형
- 함정: 생성 코드는 저장소가 아니라 배포 tarball 에 — GitHub 소스로 바로 빌드하면 OCaml 필요(설명 문구)

```
(* This file contains the instruction scheduler, which finds an
   efficient ordering for a given list of instructions.
   The scheduler analyzes the DAG (directed acyclic graph) formed by
   the instruction dependencies, and recursively partitions it. *)
```

