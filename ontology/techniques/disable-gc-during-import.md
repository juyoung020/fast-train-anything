# 최상위 import 동안 gc 끄기(SeqIO 등 import 부작용 많을 때 기동 수 분 절약) (`disable-gc-during-import`)

- 분류: `preprocessing-reduction`
- 병목: `developer-time`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [google-research/t5x](../../analyses/google-research__t5x.md)

- 근거: [t5x/disable_gc_during_import.py · gc_disabled_import, EXPERIMENTAL_DISABLE_GC_DURING_IMPORT](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/disable_gc_during_import.py)
- 효과: claim: can save minutes of startup time; source: t5x/disable_gc_during_import.py; conditions: import 부작용 많은 라이브러리
- 학습에 쓰는 법: 평가·재시작 잡 기동 시간 단축

