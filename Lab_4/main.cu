#include <stdio.h>

#include "kernel.cu"
#include "support.h"

int main(int argc, char* argv[]) {
  Timer timer;

  // Initialize host variables ----------------------------------------------

  printf("\nSetting up the problem...");
  fflush(stdout);
  startTime(&timer);

  Matrix M_h, N_h, P_h;  // M: filter, N: input image, P: output image
  Matrix N_d, P_d;
  unsigned imageHeight, imageWidth;
  cudaError_t cuda_ret;

  /* Read image dimensions */
  if (argc == 1) {
    imageHeight = 600;
    imageWidth = 1000;
  } else if (argc == 2) {
    imageHeight = atoi(argv[1]);
    imageWidth = atoi(argv[1]);
  } else if (argc == 3) {
    imageHeight = atoi(argv[1]);
    imageWidth = atoi(argv[2]);
  } else {
    printf(
        "\n    Invalid input parameters!"
        "\n    Usage: ./convolution          # Image is 600 x 1000"
        "\n    Usage: ./convolution <m>      # Image is m x m"
        "\n    Usage: ./convolution <m> <n>  # Image is m x n"
        "\n");
    exit(0);
  }

  /* Allocate host memory */
  M_h = allocateMatrix(FILTER_SIZE, FILTER_SIZE);
  N_h = allocateMatrix(imageHeight, imageWidth);
  P_h = allocateMatrix(imageHeight, imageWidth);

  /* Initialize filter and images */
  initMatrix(M_h);
  initMatrix(N_h);

  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));
  printf("    Image: %u x %u\n", imageHeight, imageWidth);
  printf("    Mask: %u x %u\n", FILTER_SIZE, FILTER_SIZE);

  // Allocate device variables ----------------------------------------------

  printf("Allocating device variables...");
  fflush(stdout);
  startTime(&timer);

  N_d = allocateDeviceMatrix(imageHeight, imageWidth);
  P_d = allocateDeviceMatrix(imageHeight, imageWidth);

  cudaDeviceSynchronize();
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Copy host variables to device ------------------------------------------

  printf("Copying data from host to device...");
  fflush(stdout);
  startTime(&timer);

  /* Copy image to device global memory */
  copyToDeviceMatrix(N_d, N_h);

  /* Copy mask to device constant memory */

  cudaMemcpyToSymbol(M_c, M_h.elements,
                     sizeof(float) * FILTER_SIZE * FILTER_SIZE);

  cudaDeviceSynchronize();
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Launch kernel ----------------------------------------------------------
  printf("Launching kernel...");
  fflush(stdout);
  startTime(&timer);

  dim3 dim_block(BLOCK_SIZE, BLOCK_SIZE);
  dim3 dim_grid((imageWidth + TILE_SIZE - 1) / TILE_SIZE,
                (imageHeight + TILE_SIZE - 1) / TILE_SIZE);

  convolution<<<dim_grid, dim_block>>>(N_d, P_d);
  cuda_ret = cudaGetLastError();
  if (cuda_ret != cudaSuccess) {
    fprintf(stderr, "\nCUDA Error: %s\n", cudaGetErrorString(cuda_ret));
    exit(-1);
  }

  cuda_ret = cudaDeviceSynchronize();
  if (cuda_ret != cudaSuccess) FATAL("Unable to launch/execute kernel");

  cudaDeviceSynchronize();
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Copy device variables from host ----------------------------------------

  printf("Copying data from device to host...");
  fflush(stdout);
  startTime(&timer);

  copyFromDeviceMatrix(P_h, P_d);

  cudaDeviceSynchronize();
  stopTime(&timer);
  printf("%f s\n", elapsedTime(timer));

  // Verify correctness -----------------------------------------------------

  printf("Verifying results...");
  fflush(stdout);

  verify(M_h, N_h, P_h);

  // Free memory ------------------------------------------------------------

  freeMatrix(M_h);
  freeMatrix(N_h);
  freeMatrix(P_h);
  freeDeviceMatrix(N_d);
  freeDeviceMatrix(P_d);

  return 0;
}
