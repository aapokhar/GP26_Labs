__global__ void vec_add_kernel(float const* A, float const* B, float* C,
                               const int n) {
  // Calculate global thread index based on the block and thread indices ----

  int i = blockDim.x * blockIdx.x + threadIdx.x;

  // Use global index to determine which elements to read, add, and write ---

  if (i < n) C[i] = A[i] + B[i];
}
