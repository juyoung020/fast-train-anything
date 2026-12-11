# pytorch/helion — 타일 DSL + 차분 진화 자동 조정

커밋 `17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1`. README·autotuner 일부를 읽음. relevance core.

## 기법
1. **차분 진화 자동 조정** (`differential-evolution-autotune`) — 커널에서 설정 공간을 자동 도출(블록·루프순서·L2 그룹·언롤·워프특화·스테이지·다중버퍼·인덱싱 pointer/block_ptr/TensorDescriptor·PID 매핑).
2. **의심 후보 재측정** (`rebenchmark-suspicious-finalists`) — 상위 8개만 격리 프로세스에서 다시 측정.
3. **L2 그룹 타일 순서** (`l2-tile-rasterization-swizzle`, 기존).

## 출처
- https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/README.md
- https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/differential_evolution.py
- https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/base_search.py
