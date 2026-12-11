# 이웃 수 세기 커널 → exclusive_scan 으로 오프셋 → 같은 탐색을 다시 돌며 ID 기록(원자 연산 없는 가변 길이 출력) (`count-scan-write-two-pass`)

- 분류: `memory-layout`
- 병목: `correctness-risk`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- 근거: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · neighborSearchNum / neighborSearchID (thrust::exclusive_scan)](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- 학습에 쓰는 법: 개체당 가변 개수 결과를 원자 연산·고정 상한 없이 결정적으로 압축
- 함정: 탐색을 두 번 수행(연산 2배) — 대신 메모리 정확·결정적

