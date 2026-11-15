#include <cuda.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <math.h>
#include <stdio.h>

#include "kernel.cu"
#include "support.h"

int main(int argc, char** argv) {
  Timer timer;
  cudaError_t cuda_err;

  // Initialize host variables ----------------------------------------------

  printf("\nSetting up the problem...");
  fflush(stdout);
  startTime(&timer);

  unsigned int n;
  if (argc == 1) {
    n = 10000;
  } else if (argc == 2) {
    n = atoi(argv[1]);
  } else {
    printf(
        "\n    Invalid input parameters!"
        "\n    Usage: ./vecadd               # Vector of size 10,000 is used"
        "\n    Usage: ./vecadd <m>           # Vector of size m is used"
        "\n");
    exit(0);
  }

  float* A_h = (float*)malloc(sizeof(float) * n);
  for (unsigned int i = 0; i < n; i++) {
    A_h[i] = (rand() % 100) / 100.00;
  }

  float* B_h = (float*)malloc(sizeof(float) * n);
  for (unsigned int i = 0; i < n; i++) {
    B_h[i] = (rand() % 100) / 100.00;
  }

  float* C_h = (float*)malloc(sizeof(float) * n);

  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));
  printf("    Vector size = %u\n", n);

  // Allocate device variables ----------------------------------------------

  printf("Allocating device variables...");
  fflush(stdout);
  startTime(&timer);

  float *A_d, *B_d, *C_d;
  cudaMalloc((void**)&A_d, sizeof(float) * n);
  cudaMalloc((void**)&B_d, sizeof(float) * n);
  cudaMalloc((void**)&C_d, sizeof(float) * n);

  cudaDeviceSynchronize();
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Copy host variables to device ------------------------------------------

  printf("Copying data from host to device...");
  fflush(stdout);
  startTime(&timer);

  cudaMemcpy(A_d, A_h, sizeof(float) * n, cudaMemcpyHostToDevice);
  cudaMemcpy(B_d, B_h, sizeof(float) * n, cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Launch kernel ----------------------------------------------------------

  printf("Launching kernel...");
  fflush(stdout);
  startTime(&timer);

  const unsigned int num_threads_per_block = 64;
  const unsigned int num_blocks = ceil((float)n / num_threads_per_block);
  vec_add_kernel<<<num_blocks, num_threads_per_block>>>(A_d, B_d, C_d, n);

  cuda_err = cudaGetLastError();
  if (cuda_err != cudaSuccess)
    FATAL("\nCuda Error: %s", cudaGetErrorString(cuda_err));

  cuda_err = cudaDeviceSynchronize();
  if (cuda_err != cudaSuccess) FATAL("Unable to launch kernel");
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Copy device variables to host ----------------------------------------

  printf("Copying data from device to host...");
  fflush(stdout);
  startTime(&timer);

  cudaMemcpy(C_h, C_d, sizeof(float) * n, cudaMemcpyDeviceToHost);

  cudaDeviceSynchronize();
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Verify correctness -----------------------------------------------------

  printf("Verifying results...");
  fflush(stdout);

  verify(A_h, B_h, C_h, n);

  // Free memory ------------------------------------------------------------

  free(A_h);
  free(B_h);
  free(C_h);

  cudaFree(A_d);
  cudaFree(B_d);
  cudaFree(C_d);

  return 0;
}
