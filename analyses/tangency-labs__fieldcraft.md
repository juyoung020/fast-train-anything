# tangency-labs/fieldcraft — 순수 Rust 구조·열·유체 솔버 (relevance: core)

## 개요
파라메트릭 부품을 넣으면 검증된 결과를 내놓는 모델러다. 자동 육면체·사면체 메시, 비선형 암시·명시 FEA, 열전달, 격자 볼츠만(LBM) CFD를 갖췄다. 성능 쪽 핵심은 두 가지다. ① `crates/lbm-gpu`: wgpu/WGSL f32 백엔드(셰이더 3,211줄). ② `crates/solver`: 병렬 희소 직접해법인데 스레드 수가 달라도 결과가 비트 단위로 같다. CPU f64 경로를 정답으로 삼고, GPU는 양별 허용오차로 대조한다.

## 속도 주장 (docs/manual/fluid/gpu.md, 세 번 평균, TRT)
| 장치 | 경우 | 제자리(AA) MLUPS | 두 버퍼 MLUPS |
|---|---|---|---|
| RTX 4090, Vulkan | periodic 128³ | 3897 | 2578 |
| RTX 4090 | sphere 128³ | 3572 | 2441 |
| GB10, Vulkan | periodic 128³ | 1224 | 656 |
| M4 Max, Metal | periodic 128³ | 1364 | 937 |
| M4 Max 실사용 solve(1.18e9 갱신) | CPU f64 65 M/s | GPU 328 M/s (약 5배) | |

- 두 버퍼 방식은 4090에서 약 0.8 TB/s로 메모리 대역폭이 한계다. 그래서 바이트를 절반으로 줄이면 그만큼 바로 빨라진다.
- regularized 충돌은 -14~20 %, hrr 충돌은 -34~36 %다(속도 패스가 76 B를 더 읽기 때문).
- 1만 스텝 미만 실행은 매 스텝 힘 이력을 읽어 오느라 표의 수치에 한참 못 미친다.

## 기법
1. **AA 제자리 스트리밍** (`aa-inplace-streaming`, `lbm.wgsl::collide`): 버퍼 하나로 짝수 스텝과 홀수 스텝의 주소 규칙을 번갈아 쓴다. 스레드는 자기가 읽은 주소에만 쓰므로 경쟁 상태가 없다. 셀 갱신당 152 B(두 버퍼 방식은 304 B)이고 128³에서 152 MiB 버퍼 하나가 줄어든다.
   함정: 경계 링크 규칙은 gather 패스에서 원본 값을 먼저 저장한 뒤 scatter 패스에서 써야 한다. 그러지 않으면 다른 링크가 읽을 충돌 후 값을 덮어쓴다.
2. **편차 저장 FP32** (`deviation-storage-fp32`): f_q 대신 h_q = f_q − w_q를, 온도는 T − T0를 저장한다. 값이 작아 f32 유효숫자가 실제로 필요한 부분에 쓰인다(Krüger 2017 §13.3.4). 함정: 항력처럼 큰 두 힘의 작은 차이는 상대오차가 2~6e-5로 커진다.
3. **override 상수로 셰이더 특수화**: AA_MODE, MRT, SMAGORINSKY, SA, WG(워크그룹 크기) 등을 런타임 if 대신 파이프라인 특수화로 처리한다.
4. **묶음 제출과 장치 내 피드백**: 최대 64 스텝을 묶어 제출하고 발산은 묶음 끝에서 검사한다. 팬 곡선 피드백(`fan_partials` → `fan_update`)은 장치 안에서 매 스텝 돌고 리드백은 요청할 때만 한다(존당 16 B).
5. **스레드 수와 무관한 비트 동일성**: PANEL=64, TILE=64가 연산 순서를 정하고, 나머지 상수(BATCH_BYTES 등)는 일만 나눈다. `tests/speed.rs`가 1, 3, 4 스레드와 전체 스레드에서 `to_bits()` 결과가 같은지 assert한다.
6. **실측 튜닝 상수**: BATCH_BYTES 32 MB의 근거가 문서에 있다. 8개 모델(57k~918k 미지수)과 i7-13700KF로 쟀고, 8 MB에서 7~15 %, 32 MB에서 추가 3~9 % 빨라진다. 1 스레드에서는 배치를 끈다(7.31 s → 6.79 s). 두 실행 사이 잡음 1 % 안에 드는 값들은 같다고 보고 중간값을 고른다.
7. **사전 메모리 예산**: `lbm/src/memory.rs`가 셀당 바이트를 배열 단위로 합산하고, 할당 전에 상한과 기계 한도로 거부한다. 거부 메시지에는 무엇을 바꾸면 되는지 적는다. 분해 크기도 할당 전에 상한을 검사한다.
8. **조용한 건너뛰기 금지** (`throughput.rs::admit_gpu`): 필요한 장치가 없거나 설정이 실패하면 벤치를 통과로 처리하지 않고 실패로 남긴다. 오류 문구만 보고 건너뛰는 것도 금지한다.
9. **드라이버 버그 회피**: NVIDIA GB10 드라이버 580.159가 `c_q` 조건이 붙은 루프를 잘못 컴파일한다. 그래서 이웃을 ±x, ±y, ±z로 풀어 썼다.

## 검증·측정
- `lbm-gpu/tests/verification.rs`: 모든 충돌 연산자와 두 레이아웃에서 CPU 결과와 대조한다. 허용오차는 속도 2e-5, 밀도 1e-6, 벽 힘 5e-5, 질량 드리프트 1e-6 미만이다.
- 같은 장치에서 두 번 돌리면 비트 단위로 같아야 한다. 전단파 감쇠율은 선형 해석 해와 4.2e-7 안에서 맞는다.
- `lbm/tests/benchmark.rs`: Schäfer–Turek 2D-1의 항력, 양력, 압력차를 출판된 구간과 비교한다. `tests/oracle`에는 이론해 대조 케이스가 784개 있다.
- 처리량 측정: 파이프라인 생성 시간은 따로 출력하고, 프로파일 모드 처리량은 대표값으로 쓰지 않는다. LES 변형들은 별도 프로세스로 번갈아 돌려 중앙값을 낸다.

## 반면교사
- 짧은 실행에서 매 스텝 리드백을 하면 GPU 이득이 사라진다(3,200 스텝에서 31~82 M/s).
- timestamp 프로파일을 켠 처리량은 대표값이 아니다.

## 학습에 쓰는 법
격자형 물리를 넣은 RL 환경이라면 다음을 그대로 가져올 수 있다.
- 대역폭 한계 커널은 제자리 갱신으로 바꾼다.
- f32 상태는 편차로 저장한다.
- K 스텝 묶음 뒤 플래그를 한 번만 읽는다.
- 환경 수를 정하기 전에 메모리 예산을 미리 계산한다.
- 워커 수가 바뀌어도 비트 재현되게 리덕션 순서를 고정한다.

## 출처
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/memory.rs
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/tests/throughput.rs
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/solver/tests/speed.rs
