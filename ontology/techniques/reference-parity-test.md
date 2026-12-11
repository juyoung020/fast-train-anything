# 재구현 결과를 원본과 비교해 불일치 목록으로 반복 개선(Study→Build→Check→Ready) (`reference-parity-test`)

- 분류: `verification`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 12개

다른 이름: GPU f32 백엔드를 CPU f64 참조와 모든 충돌·두 레이아웃에서 대조 / JSBSim 상태(AB 적분 이력·FLCS 지연 버퍼·탱크 포함)를 통째 복사 후 1 프레임씩 모든 중간량 대조 / PyTorch 참조(train_gpt2.py)가 저장한 상태로 로짓·손실·10스텝 손실을 대조 / 같은 문제를 dense 경로와 OCP 구조 경로로 풀어 반복 순서 전체(mu, 원·쌍대 변수)를 비교 / 기준 baseband npz 저장 후 수치 변화량으로 검토 / 다언어(Octave·NumPy·Torch·Julia) 동일 작업 벤치 + 정규식 지표로 결과 동일성 강제 / 모델마다 test_data_set_* 입력/기대출력(.pb/.npz)으로 백엔드 대조 / 모듈별 *_test.py 가 mujoco.mj_step/mj_forward 와 필드별 대조 / 배치판과 순차판의 궤적·제어·다음 상태 원소별 대조 / 생성 C 출력과 Keras/ONNX 출력을 16진 부동소수로 저장해 상대오차(128 eps) 대조 / 엔진마다 작은 픽스처로 참조 구현과 CI 대조 / 재구현 결과를 원본과 비교해 불일치 목록으로 반복 개선(Study→Build→Check→Ready)

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [c/deepseek_v4_tiny/ref.json · tiny fixture reference](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/deepseek_v4_tiny/ref.json)
- 학습에 쓰는 법: 커스텀 커널 정책 추론은 작은 모델 픽스처로 참조와 대조하는 CI 를 둔다.

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/forward_test.py · (CPU MuJoCo 대조)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward_test.py)
- 학습에 쓰는 법: GPU 환경 포팅은 CPU 원본과 필드별 allclose 테스트를 모듈마다 짝으로.

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fdm_verify.py · fdm_verify](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fdm_verify.py), [docs/verification.md · 2. Method](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/verification.md)
- 효과: claim: 조종면 오차 0, 커널 열이 torch 열과 표시 자릿수까지 일치; source: docs/verification.md; conditions: 13 입력 × 4 비행조건, float64
- 학습에 쓰는 법: 시뮬 포팅은 궤적이 아니라 참조 상태를 복사한 뒤 한 스텝 중간량 대조로 검증한다.
- 함정: 궤적 오차는 충실도 검사가 아니다: 버그 수정으로 1프레임 오차가 300–2,000배 줄어도 60 s 궤적 오차는 20 %만 줄었다
- 함정: 힘과 상태의 행 정렬을 한 칸 틀리면 정확한 FCS 가 1e-3 틀린 것처럼 보인다

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [test_gpt2.cu · main (gpt2_124M_debug_state.bin)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/test_gpt2.cu)
- 학습에 쓰는 법: 직접 짠 커널 학습은 프레임워크 참조와 몇 스텝 손실 대조를 CI로.

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [unittest/dense/dense_vs_ocp_regression_test.cpp · TEST(DenseVsOcpRegression, IterationSequenceMatches)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/unittest/dense/dense_vs_ocp_regression_test.cpp)
- 학습에 쓰는 법: 구조 특화 고속 풀이를 범용 밀집 풀이와 반복마다 대조해 회귀 방지

```
ASSERT_EQ(dense_nlp->log.size(), ocp_nlp->log.size())
EXPECT_NEAR(d.mu, o.mu, kTol) << "iter " << k << ": mu";
```

### [onera/acetone](../../analyses/onera__acetone.md)

- 근거: [src/acetone_nnet/cli/compare.py · compare_floats (epsilon=128*sys.float_info.epsilon, float.fromhex)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/cli/compare.py)
- 학습에 쓰는 법: 포팅·생성한 추론/시뮬 코드를 원본과 hex 부동소수로 대조하면 출력 형식 오차 없이 ulp 수준 비교가 된다
- 함정: 10진 출력은 반올림 오차가 섞이므로 float.hex로 저장(코드가 그렇게 함)

### [onnx/models](../../analyses/onnx__models.md)

- 근거: [README.md · Usage - Test data starter code](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/README.md)
- 학습에 쓰는 법: 학습한 정책을 ONNX 등으로 내보낼 때 원본 프레임워크 출력과 고정 입력 세트로 대조해 내보내기 오류를 잡는다.

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/capture_reference.py · --out before.npz / --compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/capture_reference.py), [benchmarks/baseline/cpu_reference.npz · cpu_reference.npz / cpu_reference_after.npz](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/baseline/cpu_reference.npz)
- 학습에 쓰는 법: 시뮬 수정 전후 고정 장면 출력 저장 → 어디가 얼마나 바뀌었는지 수치로 리뷰
- 함정: 의도적 결과 변경(버그 수정)은 실패 assert 더미 대신 변화량 표로 검토하도록 설계

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- 근거: [benchmarks/README.md · run_suite.py (parity checks)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/benchmarks/README.md), [benchmarks/.harness/suite.json · (parity regex)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/benchmarks/.harness/suite.json)
- 학습에 쓰는 법: 시뮬 포팅판 벤치에 결과 동일성 검사를 같이 묶어 빠르지만 틀린 판을 배제
- 함정: runmat 바이너리가 없으면 cargo run으로 폴백(컴파일 시간 섞일 위험, README 경고)

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- 근거: [tests/test_batched_sims.py · test_batched_operators](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/tests/test_batched_sims.py)
- 학습에 쓰는 법: 배치/GPU 포팅 환경은 원본 단일 환경과 같은 입력에서 한 스텝 결과를 대조하는 테스트를 둔다
- 함정: 허용오차가 5e-2(로터 속도 1) 로 느슨함. 적분기 자체가 다름(solve_ivp RK45 대 torchdiffeq)

```
assert np.all(np.abs(batch_next_state[key][j].cpu().numpy() - seq_next_state[key]) < 5e-2)
```

### [storytold/craft-anything](../../analyses/storytold__craft-anything.md)

- 근거: [README.md · How it works (3. Check: compare the build with the original)](https://github.com/storytold/craft-anything/blob/58695f1c9a997a02d49876fd9d678fa9d565cd59/README.md)
- 학습에 쓰는 법: 추정: 시뮬레이터를 다른 언어·GPU로 포팅할 때 원본 대비 불일치 목록을 자동 생성해 에이전트 루프로 좁혀 가는 구조의 참고.

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm-gpu/tests/verification.rs · every case against the CPU](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/tests/verification.rs), [crates/lbm/src/backend.rs · The CPU result is the reference](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/backend.rs)
- 학습에 쓰는 법: GPU 환경 포팅은 같은 초기상태에서 CPU 참조와 필드별 허용오차 대조를 CI로.
- 함정: NVIDIA GB10 드라이버(580.159)가 c_q 조건 루프를 잘못 컴파일 → 이웃을 ±x,±y,±z 명시로 풀어 씀.

