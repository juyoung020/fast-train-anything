# TVM 으로 커널 후보(타일·묶음 크기) 를 생성해 대상 장비에서 측정, 장비·모델별 결과(kcfg.ini, kernels.cc) 를 저장해 배포 (`autotuning-codegen-per-device`)

- 분류: `autotuning`
- 병목: `developer-time`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [microsoft/T-MAC](../../analyses/microsoft__T-MAC.md)

- 근거: [deploy/compile.py · 커널 컴파일·튜닝](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/deploy/compile.py), [deploy/tuned/aarch64-llama-2-7b-4bit/kcfg.ini · 튜닝 결과 설정](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/deploy/tuned/aarch64-llama-2-7b-4bit/kcfg.ini), [docs/codegen.md · 코드 생성 문서](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/docs/codegen.md)
- 학습에 쓰는 법: 대상 엣지 장비에서 한 번 튜닝한 커널 설정을 모델과 함께 배포

