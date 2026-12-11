# deepseek-ai/Engram — 조건부 메모리
N-gram 해시 임베딩(O(1) 룩업)을 MoE 와 다른 희소성 축으로. 데모: 토큰 압축표 → 층별 곱수·XOR 혼합 → 헤드마다 서로 다른 소수 mod → MultiHeadEmbedding(오프셋 연결 하나의 nn.Embedding). 주소가 입력만으로 결정되어 큰 표를 호스트로(논문 arXiv 2601.07372: 100B 표 <3%). 운영은 DeepInfer ENP 샤딩 + RDMA 읽기, 커널은 TileKernels engram_*.
출처: https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py
