# ibench/asmbench 마이크로벤치 실측으로 명령어 처리량·지연 DB를 채우고 PMEvo 결과 가져오기 (`microbench-calibrated-machine-model`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/OSACA](../../analyses/RRZE-HPC__OSACA.md)

- 근거: [osaca/data/model_importer.py · 마이크로벤치 결과 가져오기](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/data/model_importer.py), [osaca/data/pmevo_importer.py · PMEvo 포트 매핑 가져오기](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/data/pmevo_importer.py)
- 학습에 쓰는 법: 대상 CPU(Grace·Zen)의 실제 명령어 비용을 근거로 SIMD 커널 설계

