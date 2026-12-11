# manual_gc_interval — 모든 GPU 프로세스가 같은 스텝에 GC해 호스트 중단 시점을 정렬 (`manual-gc-schedule`)

- 분류: `thread-sync-reduction`
- 병목: `gpu-idle`, `python-overhead`, `straggler`, `tail-latency`
- 사용 저장소: 4개

다른 이름: CUDA 그래프 학습 중 gc.disable, 에폭 사이에만 gc.collect / GarbageCollector 콜백 — 자동 GC 끄고 정해진 스텝에 수집 / Python 자동 GC를 끄고(gc.disable) N스텝마다 모든 랭크가 같은 시점에 gc.collect(1), 영구 객체는 gc.freeze / manual_gc_interval — 모든 GPU 프로세스가 같은 스텝에 GC해 호스트 중단 시점을 정렬

## 사례

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · Lowering Host Overhead and Jitters / TrainingConfig.manual_gc_interval](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- 학습에 쓰는 법: 동기 다중 GPU 학습의 GC 지터 제거.

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- 근거: [src/olmo_core/train/callbacks/garbage_collector.py · GarbageCollectorCallback](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/callbacks/garbage_collector.py)
- 학습에 쓰는 법: 다중 랭크 GC 정지 낙오자 제거.

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/training/base.py · DiffusionTrainer.fit (use_manual_gc)](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- 학습에 쓰는 법: 그래프 재생 루프에서 파이썬 GC 가 불규칙하게 끼어드는 꼬리 지연을 없애기 위해 이터 경계에서만 GC 를 돌린다.
- 함정: finally 에서 gc.enable 복구 필수

```
use_manual_gc = self.config.cuda_graph.enabled
if use_manual_gc:
    gc.disable()
...
# Run GC in the gap between epochs (no CUDA graph in flight)
if use_manual_gc:
    gc.collect()
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [torchtitan/tools/garbage_collector.py · GarbageCollector (gc_freq, collect, freeze)](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/tools/garbage_collector.py)
- 학습에 쓰는 법: 다중 GPU 동기 학습에서 랭크마다 다른 시점의 GC 정지가 전체를 늦추는 것을 막는다.

```
# used to avoid stragglers in garbage collection
gc.disable()
self.collect("Initial GC collection")
```

