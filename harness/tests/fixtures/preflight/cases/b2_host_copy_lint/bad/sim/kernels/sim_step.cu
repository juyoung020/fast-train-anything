__global__ void sim_step_kernel(float* state, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) state[i] += 1.0f;
}
void sim_step_launch(float* state, float* host, int n) {
    sim_step_kernel<<<(n + 255) / 256, 256>>>(state, n);
    cudaMemcpy(host, state, n * sizeof(float), cudaMemcpyDeviceToHost);
}
