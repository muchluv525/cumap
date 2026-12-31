// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/cuda_to_hip.h"

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace colmap {
namespace mvs {

// Rotate each slice by 90 degrees counter-clockwise. Pitches are in bytes.
template <typename T>
void CudaRotate(const T* input,
                T* output,
                const int width,
                const int height,
                const size_t pitch_input,
                const size_t pitch_output,
                const size_t depth = 1);

////////////////////////////////////////////////////////////////////////////////
// Implementation
////////////////////////////////////////////////////////////////////////////////

#if defined(__CUDACC__) || defined(__HIPCC__)

namespace internal {

constexpr int kRotateTile = 32;
constexpr int kRotateRows = 8;

template <typename T>
__global__ void CudaRotateKernel(T* output_data,
                                 const T* input_data,
                                 const int width,
                                 const int height,
                                 const size_t input_pitch,
                                 const size_t output_pitch) {
  const size_t slice = blockIdx.z;
  const auto* input = reinterpret_cast<const char*>(input_data) +
                      slice * height * input_pitch;
  auto* output = reinterpret_cast<char*>(output_data) +
                 slice * width * output_pitch;
  const int x0 = blockIdx.x * kRotateTile;
  const int y0 = blockIdx.y * kRotateTile;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  if constexpr (std::is_arithmetic_v<T> && sizeof(T) <= 8) {
    // Pad each row by one bank word (or one element for wider types).
    // Both global reads and writes then run along contiguous rows.
    constexpr int kPad = sizeof(T) < 4 ? 4 / sizeof(T) : 1;
    __shared__ T tile[kRotateTile][kRotateTile + kPad];
#pragma unroll
    for (int offset = 0; offset < kRotateTile; offset += kRotateRows) {
      const int i = ty + offset;
      if (x0 + tx < width && y0 + i < height) {
        const auto* row =
            reinterpret_cast<const T*>(input + (y0 + i) * input_pitch);
        tile[i][tx] = row[x0 + tx];
      }
    }
    __syncthreads();

    // (x, y) -> (y, width - 1 - x). Transpose the bounds as well so
    // partial tiles never read an uninitialized shared-memory element.
#pragma unroll
    for (int offset = 0; offset < kRotateTile; offset += kRotateRows) {
      const int i = ty + offset;
      if (y0 + tx < height && x0 + i < width) {
        const int output_y = width - 1 - (x0 + i);
        auto* row = reinterpret_cast<T*>(output + output_y * output_pitch);
        row[y0 + tx] = tile[tx][i];
      }
    }
  } else {
    // Avoid allocating a shared tile for potentially large custom types.
    for (int i = ty; i < kRotateTile; i += kRotateRows) {
      if (x0 + tx < width && y0 + i < height) {
        const auto* src =
            reinterpret_cast<const T*>(input + (y0 + i) * input_pitch);
        const int output_y = width - 1 - (x0 + tx);
        auto* dst = reinterpret_cast<T*>(output + output_y * output_pitch);
        dst[y0 + i] = src[x0 + tx];
      }
    }
  }
}

}  // namespace internal

template <typename T>
void CudaRotate(const T* input,
                T* output,
                const int width,
                const int height,
                const size_t pitch_input,
                const size_t pitch_output,
                const size_t depth) {
  if (width <= 0 || height <= 0) return;
  const dim3 block_dim(internal::kRotateTile, internal::kRotateRows);
  // CUDA grid.z is limited to 65535. Ordinary PatchMatch volumes need
  // just one launch, regardless of their number of source views.
  constexpr size_t kMaxSlices = 65535;
  for (size_t first = 0; first < depth; first += kMaxSlices) {
    const dim3 grid_dim((width - 1) / internal::kRotateTile + 1,
                        (height - 1) / internal::kRotateTile + 1,
                        static_cast<unsigned int>(
                            std::min(depth - first, kMaxSlices)));
    const auto* src = reinterpret_cast<const char*>(input) +
                      first * height * pitch_input;
    auto* dst = reinterpret_cast<char*>(output) + first * width * pitch_output;
    internal::CudaRotateKernel<<<grid_dim, block_dim>>>(
        reinterpret_cast<T*>(dst),
        reinterpret_cast<const T*>(src),
        width,
        height,
        pitch_input,
        pitch_output);
  }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace mvs
}  // namespace colmap
