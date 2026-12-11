# gazebosim/gz-sim 분석

## 개요
Gazebo 최신판. EnTT 기반 ECM + 시스템 플러그인, 물리 플러그인(gz-physics: DART/Bullet). 월드 하나가 프로세스 하나 — 대량 병렬 RL 구조는 아니지만 스텝 비용 절감 기법이 있음. commit b24cfea.

## 속도 주장
없음.

## 기법
1. **변경 링크만 동기화** — `src/systems/physics/Physics.cc` `ChangedLinks`: 엔진이 `ChangedWorldPoses` 를 주면 그것만, 아니면 전 링크 순회. `linkWorldPoses` 로 포즈 불변 링크 건너뜀.
2. **정적 엔티티 집합** — `staticEntities`.
3. **버퍼 캐시** — `batchRayCache`(입력 clear·refill, 출력 capacity 유지), `stepOutput` 재사용.
4. **PostUpdate 병렬** — `src/SimulationRunner.cc`: 시스템별 상주 스레드 + 시작/종료 `Barrier`, 월드 SDF `parallel_postupdates` 정책.
5. **RTF 0 = 무대기** — `updatePeriod = stepSize / RTF`, RTF≈0 이면 0 ms.
6. **스냅샷 리셋** — `ResetTo(initialEntityCompMgr)`.

## 검증·측정
Google Benchmark(`test/benchmark/each.cc`, `ecm_serialize.cc`, `server_run.cc`) → JSON → `compare.py`. CPU 거버너 performance 고정 안내.

## 출처
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/test/benchmark/README.md
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/test/benchmark/each.cc
