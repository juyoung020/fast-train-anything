# CPU→GPU 포팅을 계획→리팩터→번역→평가 라운드로 돌리며 (`frozen-reference-copy-port-loop`)

- 분류: `sim-porting`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개

다른 이름: CPU→GPU 포팅을 계획→리팩터→번역→평가 라운드로 돌리며, 원본을 {fn}_reference 로 동결해 두고 정확도·성능 스크립트 분리, 마지막 정상 커밋 기록, 단계당 3회 실패 시 중단

## 사례

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- 근거: [skills/nsight-port-cpu-to-gpu/SKILL.md · {fn}_reference / Stop after 3 attempts per step](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nsight-port-cpu-to-gpu/SKILL.md)
- 학습에 쓰는 법: 시뮬 함수를 GPU 로 옮길 때 같은 바이너리 안에 동결 참조판을 두고 매 라운드 대조한다.
- 함정: 롤백 절차(last_working_commit)를 정해 두지 않으면 망가진 상태 위에 계속 쌓음

