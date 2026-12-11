# Triton autotune 승자를 공유 파일에 저장해 다음 실행·모든 랭크가 재사용(체크포인트마다 랭크 합집합 기록) (`autotune-dispatch-cache-file`)

- 분류: `autotuning`
- 병목: `developer-time`, `recompilation`, `straggler`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: GEMM 형태(GemmDesc)별 실측 최적 커널·설정을 캐시에 모아 파일로 내보내고 다음 실행 때 들여와 튜닝 생략 / Triton autotune 승자를 공유 파일에 저장해 다음 실행·모든 랭크가 재사용(체크포인트마다 랭크 합집합 기록)

## 사례

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- 근거: [src/turbomind/kernels/gemm/dispatch_cache.cu · DispatchCache::Export, DispatchCache::Import, ExportDispatchCache](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/gemm/dispatch_cache.cu)
- 학습에 쓰는 법: 학습 시작 때마다 하는 커널 자동 튜닝 결과를 파일로 저장해 재시작 비용을 없앤다
- 함정: 형식 헤더·크기 검사로 다른 버전 캐시를 거부(Unsupported dispatch cache format)

```
std::map<GemmDesc, Flat>   cache_;
...
int DispatchCache::Export(std::ostream& os) const
int DispatchCache::Import(std::istream& is)
```

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- 근거: [src/axolotl/integrations/kernels/README.md · Autotune warm-start cache (autotune_cache_path)](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/README.md), [src/axolotl/integrations/kernels/autotune_cache.py · _autotuners](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/autotune_cache.py)
- 학습에 쓰는 법: 분산 학습에서 랭크별 autotune 시점 차이가 collective 장벽 대기로 번지는 것을 막는다
- 함정: 후보 설정 행렬이 바뀌었으면 레코드를 무시해야 함

```
Under expert parallelism that benchmark lands at different moments on different
ranks, which DeepEP's combine barrier reads as a straggler. autotune_cache_path persists the winners
```

