__global__ void sim_step_kernel(float* state, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) state[i] += 1.0f;
}
