__global__ void matmul_tile(const float* a, const float* b, float* c, int n) {
    __shared__ float as[16][16];
    __shared__ float bs[16][16];
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc = 0.0f;
    for (int t = 0; t < n / 16; ++t) {
        as[ty][tx] = a[ty * n + t * 16 + tx];
        bs[ty][tx] = b[(t * 16 + ty) * n + tx];
        __syncthreads();
        for (int k = 0; k < 16; ++k) acc += as[ty][k] * bs[k][tx];
        __syncthreads();
    }
    c[ty * n + tx] = acc;
}
