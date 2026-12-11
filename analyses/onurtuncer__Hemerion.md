# onurtuncer/Hemerion

## 개요
STM32·FreeRTOS 대상 C++23 GNC 펌웨어 프레임워크. 같은 소스를 Renode SWIL, HWIL, FMI 2.0/3.0 공동시뮬(x86 공유라이브러리)로 빌드한다. 센서 모델은 레지스터 수준까지 정확하며, 공유메모리 SPI·I2C 버스로 실제 드라이버에 응답한다. 관련도 partial: 학습 속도에 직접 기여하지는 않는다. 참고할 가치는 프로세스 간 공유메모리 동기화, Windows 타이머 함정, 페이싱 측정, 결정론 몬테카를로 배치 설계다. modules/gnc·actuators·datalogger 는 비어 있다.

## 속도 주장 표
| 주장 | 출처 | 하드웨어 | 값 | 주의 |
|---|---|---|---|---|
| 10 시드 x 200 s 를 23~47분에 실행 | step10-monte-carlo.yml | GitHub hosted ubuntu | 시뮬 1초당 벽시계 0.7~1.4초 | 현재 비용 기록일 뿐 개선 수치가 아님. 플랜트 FMU 비용이 지배적 |
| Windows 기본 틱 때문에 비행컴퓨터 루프 ~400 ms | pacing.hpp 주석 | Windows | ~400 ms | 1 ms 해상도 적용 후 수치는 없음 |

## 기법
- **spin-then-sleep-worker-wait** (신규): 공유메모리 버스 폴링을 yield 로 256회 돌린 뒤에만 50 us sleep 으로 넘어간다 (`i2c_shm_link.cpp::backoff`). 상대가 돌고 있으면 us 단위로 응답하고, 유휴 상태면 코어를 쓰지 않는다.
- **acquire-release-phase-handshake** (신규): mutex 없이 atomic phase 하나(posted / complete / shutdown)를 acquire/release 로 주고받는 SPSC 트랜잭션.
- **windows-timer-resolution-1ms** (신규): `ScopedTimerResolution` 가 timeBeginPeriod(1) 을 호출한다. 기본 15.6 ms 틱에서는 50 us 백오프가 틱 하나로 늘어 루프가 ~400 ms 로 느려지고, 바로미터 레지스터가 폴링 사이에 덮어써졌다. 설정은 프로세스별이므로 버스의 모든 프로세스가 각자 호출해야 한다.
- **pacing-lag-report** (신규): `PacingMonitor` 는 절대 목표 시각까지 sleep 하고, 매 스텝 지연·늦은 스텝 수·최대 지연을 기록한다. 결과는 honoured 여부와 함께 사이드카 .config 에 덧붙인다. 부품 기동 대기 시간은 restart 로 기준점을 다시 잡아 지연에서 뺀다.
- **unpaced-lockstep-seed-batch** (신규): 몬테카를로는 --rtf 0 으로 락스텝 실행하므로 결과가 시드만의 함수다. 시드 N 하나에서 센서 시드와 난류 시드가 모두 파생된다.
- **fixed-capacity-buffers** (재사용): 정적 할당 `MemoryPool<T, Capacity>` 와 `QueueRegistry` (가득 차면 오류 코드).

## 검증·측정
- tests/unit: 페이싱(시계를 인자로 주입해 결정론적으로 테스트), 로그 계약, 배치 집계 스크립트 테스트.
- tests/swil: Renode 위 펌웨어를 pytest 로 구동.
- CI: sanitizers, clang-tidy, IWYU, Linux/Windows/ARM 크로스 빌드.
- 몬테카를로 판정: ANEES 를 카이제곱 밴드로, NIS 를 측정별로 판정(judge_navigation.py). 판정 결과는 보고만 하고 CI 를 실패시키지 않는다.

## 반면교사
- Windows 기본 타이머 해상도에서 sleep 기반 폴링을 쓰면 지연이 틱 단위로 폭증한다.
- GPS FMU 의 고정 UDP 포트와 공유메모리 기본 이름 때문에 한 호스트에서 시드를 병렬로 못 돌린다. 그래서 GitHub 잡 매트릭스로만 병렬화한다.
- Linux CI 에서도 case 11 시드 20개 중 9개가 실시간을 못 지켰다(스케일 1.03~1.36). 절대 목표 페이싱은 따라잡지 못한다.

## 출처
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/src/i2c_shm_link.cpp
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/examples/common/pacing.hpp
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/scripts/run_navigation_batch.py
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/.github/workflows/step10-monte-carlo.yml
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/include/hemerion/rtos_core/memory_pool.h
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/src/queue_registry.cpp
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/README.md
