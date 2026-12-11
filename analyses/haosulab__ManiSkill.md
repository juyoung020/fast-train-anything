# haosulab/ManiSkill — GPU 병렬 조작 시뮬·벤치마크

## 개요
SAPIEN(PhysX GPU 백엔드) 위 ManiSkill3. 핵심 가치는 "시뮬 버퍼 = torch 텐서"로 관측·보상·리셋을 GPU에서 끝내는 통합층.

## 속도 주장
| 출처 | 값 | 조건 |
|---|---|---|
| README | RGBD+분할 30,000+ FPS | RTX 4090, 장면 미기재 |
| README | 실세계 정책 평가 100배 빠름 | 기준 모호 |
| docs performance_benchmarking.md | Isaac Lab 보다 대부분 빠르고 메모리 적음 | CartPole, 래스터 vs 레이트레이싱(불공정 명시) |

## 기법
1. **텐서 뷰 무복사**: `px.cuda_rigid_body_data.torch()`, `query.cuda_impulses.torch()` — 시뮬 메모리를 그대로 torch로.
2. **스텝당 일괄 apply/fetch**: `_gpu_apply_all`(pose·qpos·qvel·qf·target 8종) → 시뮬 → `_gpu_fetch_all`(최대 1회/스텝). `_needs_fetch` assert로 순서 강제.
3. **부분 리셋 마스크**: `_reset_mask[env_idx] = True`, env별 배치 RNG(CPU/GPU 결과 일치 목적).
4. **GPU 배치 렌더**: 카메라 포즈를 GPU 포즈 인덱스로 연결, 전 env 한 번에 래스터.
5. **PhysX GPU 메모리 사전 설정**: 과제별 `gpu_memory_config`.

## 학습에 쓰는 법
시뮬 엔진이 GPU 버퍼를 노출하면 반드시 무복사 뷰로 관측을 만들고, 상태 쓰기는 스텝 경계 일괄 동기화. 측정 시 GPU 메모리도 함께 기록(리플레이 버퍼 여유).

## 반면교사
- apply 두 번 연속 = 정의되지 않은 동작.

## 출처
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/examples/benchmarking/profiling.py
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/docs/source/user_guide/additional_resources/performance_benchmarking.md
