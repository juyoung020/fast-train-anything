# Fire-Flyer AI-HPC (SC24, arXiv 2408.14158)
출처: https://arxiv.org/abs/2408.14158
- 10,000 PCIe A100. DGX-A100 대비 GEMM 성능 83%(본문 80%), 노드 가격 60%, 전력 2,500 W vs 4,200 W(−40%), 가성비 1.38.
- 2층 팻트리 200 Gbps IB(QM8700 40포트), 존 2개 각 약 600 노드, 존 간 작업은 동시에 1개.
- **HFReduce**: GDRCopy D2H → CPU 노드 내 리덕션 → IB 노드 간 allreduce. 186 MiB 에서 6.3~8.1 GB/s vs NCCL 1.6~4.8 GB/s, NVLink 쓰면 >10 GB/s. 이론 13.3, 현실 12 GB/s, 메모리 트래픽 데이터의 24배, 호스트 대역 320 GB/s. GDRCopy 는 MemCpyAsync 대비 호스트 메모리 읽기 약 1/3.
- HaiScale: LLaMa-13B 64→512 GPU 91%, DeepSeekMoE-16B 40→640 GPU 76.14%(320 에서 92.92%), GPT2-M FSDP 95%.
- 3FS: 이론 9 TB/s(360×200G), 실측 8 TB/s, 2,880 NVMe, 20 PiB+. 체크포인트 노드당 >10 GiB/s, 수 초, 5분 주기.
- 장애: Xid 74(NVLink) 42.57%, Xid 43 33.48%, ECC 약 2%, IB 링크 플래시 30%.
- 안정화: 주간 검증기(메모리·GEMM·allreduce), 정적 라우팅, IB SL/VL 로 트래픽 격리, DCQCN 끔, PCIe Relaxed Ordering.
