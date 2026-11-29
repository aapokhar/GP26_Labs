

#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <stdio.h>

__global__ void mysgemm(int m, int n, int k, const float* A, const float* B,
                        float* C) {
  /********************************************************************
   *
   * Compute C = A X B
   *   where A is a (m X k) matrix
   *   where B is a (k X n) matrix
   *   where C is a (m X n) matrix
   *
   ********************************************************************/
  unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
  unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row >= m || col >= n) return;

  float result = 0.0f;
  for (int i = 0; i < k; ++i) {
    result += A[row * k + i] * B[i * n + col];
  }
  C[row * n + col] = result;
}

void basicSgemm(char transa, char transb, int m, int n, int k, float alpha,
                const float* A, int lda, const float* B, int ldb, float beta,
                float* C, int ldc) {
  if ((transa != 'N') && (transa != 'n')) {
    printf("unsupported value of 'transa'\n");
    return;
  }

  if ((transb != 'N') && (transb != 'n')) {
    printf("unsupported value of 'transb'\n");
    return;
  }

  if ((alpha - 1.0f > 1e-10) || (alpha - 1.0f < -1e-10)) {
    printf("unsupported value of alpha\n");
    return;
  }

  if ((beta - 0.0f > 1e-10) || (beta - 0.0f < -1e-10)) {
    printf("unsupported value of beta\n");
    return;
  }

  // Initialize thread block and kernel grid dimensions ---------------------

  const unsigned int BLOCK_SIZE = 16;  // Use 16 X 16 thread blocks

  dim3 threads_per_block(BLOCK_SIZE, BLOCK_SIZE);
  dim3 blocks(ceil((float)n / threads_per_block.x),
              ceil((float)m / threads_per_block.y));

  // Invoke CUDA kernel -----------------------------------------------------

  mysgemm<<<blocks, threads_per_block>>>(m, n, k, A, B, C);
  cudaError_t cuerr = cudaGetLastError();
  if (cuerr != cudaSuccess) {
    fprintf(stderr, "\nCuda Error: %s\n", cudaGetErrorString(cuerr));
    exit(-1);
  }
}
