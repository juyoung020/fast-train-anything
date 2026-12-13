# 온톨로지가 아직 비어 있는 영역
v1 목적(Rust 호스트 + CUDA 커널로 RL + 시뮬을 처음부터 다시 짜기) 기준으로 비어 있는 영역. 채울 때는 `tfa onto update` 로 저장소를 넣습니다.
1. **오프폴리시 RL (SAC·TD3·DQN·리플레이)**: 관련 기법이 3건뿐. GPU 상주 SoA 링 리플레이(그래프 안 쓰기 포인터·무작위 gather·에피소드 경계), 합 트리 PER, 높은 UTD·앙상블 크리틱 배치 GEMM, Polyak 타깃 갱신 융합, tanh-가우시안 log-prob 수치 안정, 장치 안 엔트로피 온도 조정. 후보: leanrl, sbx, torchrl, fast-td3, tdmpc2.
2. **Rust ↔ CUDA 시스템 공학**: `build.rs`+`nvcc` 커널별 플래그, `#[repr(C)]` FFI 불변식, Windows WDDM(런치 묶기·TDR 2초 피하기), cuBLASLt 휴리스틱 캐시·아레나 워크스페이스, pinned 메모리와 Drop 안전. 후보: cudarc, cubecl, burn, dfdx, NVIDIA 공식 샘플.
3. **관절 강체·접촉 GPU 물리의 구현 패턴**: ABA/CRBA/RNEA 병렬화 선택, 광역 충돌(SAP·LBVH·공간 해시), 분기 없는 협역(GJK/EPA·SAT·SDF), 접촉 솔버(PGS·TGS·XPBD·ADMM·Newton)의 워프 협동 구현·웜스타트. 후보: mujoco_warp·newton·Genesis·brax·warp 심층 재추출.
4. **관측·행동·정책 구조**: 픽셀 관측(uint8 정규화 융합·프레임 스택·NHWC 합성곱), 순환 정책의 `done` 마스크 은닉상태·청크 BPTT, 장치 안 행동 샘플링(Gumbel-Max·역CDF), 병렬 Welford 정규화. 후보: PufferLib, SampleFactory, EnvPool, IsaacLab.
5. **`slot:loss`(1개)·`slot:scan`(8개) 메뉴**: PPO/SAC 손실·기울기 한 패스 융합, `done` 경계 포함 병렬 스캔 GAE·n-step 리턴.

구조 과제: 기법 80%가 저장소 1곳에만 나오는 단일 사례이고 임베딩 코사인 ≥ 0.88 인 미병합 중복 후보가 약 50쌍, 기법마다 `semantics`(수치 동등 여부)·`tier` 속성이 아직 없음. 7개 카드 배치를 기법당 정본 배치 하나로 합치는 일과 `cardbuild.rs` 규칙의 파일 분리도 남아 있음.
