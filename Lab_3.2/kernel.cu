#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <stdio.h>

#define TILE_SIZE 16

__global__ void mysgemm(int m, int n, int k, const float* A, const float* B,
                        float* C) {
  /********************************************************************
   *
   * Compute C = A x B
   *   where A is a (m x k) matrix
   *   where B is a (k x n) matrix
   *   where C is a (m x n) matrix
   *
   * Use shared memory for tiling
   *
   ********************************************************************/

  __shared__ float A_tile[TILE_SIZE][TILE_SIZE], B_tile[TILE_SIZE][TILE_SIZE];

  const unsigned int grow = blockIdx.y * blockDim.y + threadIdx.y,
                     gcol = blockIdx.x * blockDim.x + threadIdx.x;

  const unsigned int trow = threadIdx.y, tcol = threadIdx.x;

  float result = 0.0f;
  for (int t = 0; t < (k + TILE_SIZE - 1) / TILE_SIZE; ++t) {
    // Load the tiles into shared memory
    A_tile[trow][tcol] = grow < m && t * TILE_SIZE + tcol < k
                             ? A[grow * k + t * TILE_SIZE + tcol]
                             : 0.0f;
    B_tile[trow][tcol] = t * TILE_SIZE + trow < k && gcol < n
                             ? B[(t * TILE_SIZE + trow) * n + gcol]
                             : 0.0f;
    // Wait for all threads to fully load the tiles
    __syncthreads();

    // Multiply the tiles in shared memory
    for (int i = 0; i < TILE_SIZE; ++i) {
      result += A_tile[trow][i] * B_tile[i][tcol];
    }
    // Wait for all threads to finish their computation
    __syncthreads();
  }
  // Assign the final accumulated value to the correct global index
  if (grow < m && gcol < n) C[grow * n + gcol] = result;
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

  const unsigned int BLOCK_SIZE = TILE_SIZE;

  dim3 threads_per_block(BLOCK_SIZE, BLOCK_SIZE);
  dim3 blocks(ceil((float)n / threads_per_block.x),
              ceil((float)m / threads_per_block.y));

  // Invoke CUDA kernel -----------------------------------------------------

  mysgemm<<<blocks, threads_per_block>>>(m, n, k, A, B, C);
  cudaError_t cuerr = cudaGetLastError();
  if (cuerr != cudaSuccess) {
    fprintf(stderr, "\nCUDA Error: %s\n", cudaGetErrorString(cuerr));
    exit(-1);
  }
}
