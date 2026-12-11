# 대리모델 학습 데이터를 pickle 로 디스크 캐시 (`offline-artifact-disk-cache`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py · initialize](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py)
- 학습에 쓰는 법: 표·대리모델은 디스크에 캐시하되 입력(형상·격자·코드 버전) 해시를 키로 무효화
- 함정: 파일 이름이 기체 tag 뿐이라 형상이 바뀌어도 낡은 캐시를 그대로 씀 — 내용 해시 키가 필요

```
with open(self.filename, 'rb') as file:
    self.training = pickle.load(file)
print("\n Aerodynamic training data loaded. Delete the file and rerun to regenerate.")
```

