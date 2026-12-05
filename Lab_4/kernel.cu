#include "support.h"

#define FILTER_RADIUS (FILTER_SIZE / 2)

__constant__ float M_c[FILTER_SIZE][FILTER_SIZE];
__shared__ float tile_in[BLOCK_SIZE][BLOCK_SIZE];

__global__ void convolution(Matrix N, Matrix P) {
  /********************************************************************
  Determine input and output indexes of each thread
  Load a tile of the input image to shared memory
  Apply the filter on the input image tile
  Write the compute values to the output image at the correct indexes
  ********************************************************************/

  const int trow = threadIdx.y, tcol = threadIdx.x;

  const int row_out = trow + blockIdx.y * TILE_SIZE,
            col_out = tcol + blockIdx.x * TILE_SIZE;

  const int row_in = row_out - FILTER_RADIUS, col_in = col_out - FILTER_RADIUS;

  // Load tile elements
  tile_in[trow][tcol] =
      row_in >= 0 && row_in < N.height && col_in >= 0 && col_in < N.width
          ? N.elements[row_in * N.width + col_in]
          : 0.0f;

  // Wait until all tile elements are loaded
  __syncthreads();

  // Only compute for valid output pixels
  if (tcol < TILE_SIZE && trow < TILE_SIZE) {
    float pValue = 0.0f;
    for (int kr = 0; kr < FILTER_SIZE; kr++)
      for (int kc = 0; kc < FILTER_SIZE; kc++)
        pValue += M_c[kr][kc] * tile_in[kr + trow][kc + tcol];

    if (row_out < P.height && col_out < P.width)
      P.elements[row_out * P.width + col_out] = pValue;
  }
}
