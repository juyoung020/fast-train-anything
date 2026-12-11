# 프리필은 마이크로배치 2개 교대, 디코드는 어텐션을 두 단계로 쪼갠 5단 파이프라인으로 통신을 숨김 (`dual-microbatch-comm-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 4개

다른 이름: 배치를 마이크로배치 둘로 쪼개 한쪽 all-to-all 을 다른 쪽 계산 뒤에 숨김(프리필은 어텐션 부하가 같게 프롬프트까지 나눔, 디코드는 RDMA 발행 후 SM 반납) / 장치 배치를 2 마이크로배치로 나눠 8단계로 엇갈려 EP dispatch/combine 을 상대 마이크로배치 계산 뒤로 / 장치 배치를 mb0/mb1로 나눠 한 마이크로배치의 EP 토큰 dispatch/combine을 다른 마이크로배치의 어텐션·전문가 계산과 8단계로 인터리브, 단계 영역은 jaxpr 추적으로 자동 분할 / 프리필은 마이크로배치 2개 교대, 디코드는 어텐션을 두 단계로 쪼갠 5단 파이프라인으로 통신을 숨김

## 사례

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- 근거: [docs/guides/optimization/batch_split.md · enable_batch_split](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/batch_split.md), [src/maxtext/layers/batch_split.py · batch-split custom_vjp scan](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/layers/batch_split.py)
- 학습에 쓰는 법: 통신 의존이 있는 단계는 배치를 둘로 쪼개 핑퐁으로 통신·계산 겹침(DualPipe의 단일 장치판).
- 함정: 배치 축만 분할(시퀀스 축 아님), 기본 꺼짐.
- 함정: 작은 per-device 배치(1~2)에서 이득이 큰 설정.

### [deepseek-ai/open-infra-index](../../analyses/deepseek-ai__open-infra-index.md)

- 근거: [202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md · Computation-Communication Overlapping](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- 학습에 쓰는 법: 단계 길이가 불균형하면 단계를 더 쪼개 파이프라인을 맞춘다.

### [deepseek-ai/profile-data](../../analyses/deepseek-ai__profile-data.md)

- 근거: [README.md · Prefilling / Decoding](https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/README.md), [prefill.json · trace](https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/prefill.json)
- 학습에 쓰는 법: MoE·분산 학습에서 통신을 다른 마이크로배치 계산으로 가린다. 트레이스를 보고 겹침 여부를 확인.
- 함정: 두 마이크로배치의 계산량이 다르면 겹침이 깨짐 — 어텐션 부하 균형을 맞춰 나눈다.

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md · 8-phase schedule](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md)
- 효과: claim: DeepSeek-V3 671B 64 TPU7x -12.6% step; 1024 chips -23.5%; source: https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md; conditions: pdbs=1~2
- 학습에 쓰는 법: MoE 통신 숨기기

