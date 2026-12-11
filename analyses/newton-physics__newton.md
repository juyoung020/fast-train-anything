# newton-physics/newton

## 개요
Warp 기반 GPU 물리 우산 프로젝트. 솔버: MuJoCo(MJWarp 래핑), Featherstone, SemiImplicit, XPBD, VBD, Implicit MPM, Style3D, Kamino, Steel. 핵심 가치는 `docs/guide/performance.rst`(694행) 성능 방법론과 GPU ASV CI. relevance: core.

## 속도 주장
저장소 내 공개 수치 없음.

## 기법·방법론
1. **프레임 전체 graph 캡처** + warm-up 1프레임(시뮬이 진행됨에 유의).
2. **홀수 하위스텝 이중 버퍼 함정**: 파이썬 참조 스왑은 녹화 안 됨 → 마지막 `assign` 또는 짝수 강제.
3. **eager vs graph 대조 테스트**(substeps 4, 5, atol 1e-5).
4. **재생 간 바뀌는 값은 장치에**: 제어는 `assign`, 카운터는 커널, dt·차원·주소 변경 시 재캡처. 솔버 step() 내 파이썬 결정도 고정됨.
5. **조건부 노드**(capture_if/while, CUDA 12.4+).
6. **호스트 동기 제거**, wp.to_torch 제로카피로 보상 계산.
7. **버퍼 크기 = 장치 측 최대값 + 여유**: 너무 크면 결정적 정렬 등이 전체 용량을 훑어 느려짐.
8. **결과 보존형/변경형 분류**와 정확도 지표·수렴 기준 run.
9. **건강 지표**: NaN·overflow·정확도 먼저.
10. **측정 규칙**과 **3단 프로파일**(nsys → ncu, graph 노드 추적 분리) + 증상별 표.
11. **world 수 포화 스윕**(측정마다 별도 프로세스, mempool high watermark).
12. **replicate 전 전처리**, 13. **영속 커널 캐시·enable_backward=False**.
14. **접촉 축소** (`newton/_src/geometry/contact_reduction.py`): 법선 bin 극단·bin 최대깊이·복셀 최대깊이, `wp.static` 상수.
15. **ASV GPU CI**: 솔버 반복 평균/최대, p95, CV%, RTF.

## 반면교사
빨라 보이는 발산 run, 홀수 하위스텝, 예제 벤치의 프레임별 동기화.

## 출처
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/asv/benchmarks/simulation/bench_mujoco.py
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/.github/workflows/pr_target_aws_gpu_benchmarks.yml
