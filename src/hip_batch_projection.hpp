#pragma once

#include "hip_decode_core.hpp"

namespace whisper_turbo::hip_decode {

template<int Batch, Epilogue epilogue>
__global__ void project_w8a32_batch(const std::uint32_t* w, const float* ws,
                                    const float4* x, float* y, int rows, int cols,
                                    const float* bias) {
  static_assert(Batch == 2 || Batch == 4);
  const int row = blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (row >= rows) return;
  const int lane = threadIdx.x%32, packed_cols = cols/4, blocks = cols/32;
  const auto* codes = w+static_cast<std::size_t>(row)*packed_cols;
  float sums[Batch] = {};
  for (int i=lane; i<packed_cols; i+=32) {
    const std::uint32_t pack = codes[i];
    const float scale = ws[row*blocks+i/8];
    for (int b=0; b<Batch; ++b)
      sums[b] = fmaf(dot_q8x4(pack, x[b*packed_cols+i]), scale, sums[b]);
  }
  for (int step=16; step; step/=2)
    for (int b=0; b<Batch; ++b)
      sums[b] += __shfl_down(sums[b], step, 32);
  if (lane) return;
  for (int b=0; b<Batch; ++b) {
    float* out = y+b*rows;
    if constexpr (epilogue == Epilogue::Residual) {
      out[row] += bias[row]+sums[b];
    } else if constexpr (epilogue == Epilogue::Gelu) {
      const float v = sums[b]+bias[row];
      out[row] = 0.5f*v*(1.0f+erff(v*0.7071067811865476f));
    } else if constexpr (epilogue == Epilogue::Bias) {
      out[row] = sums[b]+(bias[row]+0.0f);
    } else {
      out[row] = sums[b];
    }
  }
}

template<int Batch>
__global__ void project_down_split4_batch(const std::uint32_t* weights,
                                           const float* scales, const float4* x,
                                           float* y, const float* bias) {
  static_assert(Batch == 2 || Batch == 4);
  constexpr int packs_per_split = F/(4*kDownWavesPerRow);
  static_assert(W%kDownRowsPerBlock == 0 && packs_per_split%32 == 0);
  const int wave = threadIdx.x/32, lane = threadIdx.x%32, split = wave%kDownWavesPerRow;
  const int row = blockIdx.x*kDownRowsPerBlock+wave/kDownWavesPerRow;
  const auto* codes = weights+row*(F/4);
  const auto* ws = scales+row*(F/32);
  float sums[Batch] = {};
  for (int i=split*packs_per_split+lane; i<(split+1)*packs_per_split; i+=32) {
    const std::uint32_t pack = codes[i];
    const float scale = ws[i/8];
    for (int b=0; b<Batch; ++b)
      sums[b] = fmaf(dot_q8x4(pack, x[b*(F/4)+i]), scale, sums[b]);
  }
  for (int step=16; step; step/=2)
    for (int b=0; b<Batch; ++b)
      sums[b] += __shfl_down(sums[b], step, 32);

  __shared__ float partial[Batch][kDownWaves];
  if (!lane)
    for (int b=0; b<Batch; ++b) partial[b][wave] = sums[b];
  __syncthreads();
  if (lane || split) return;
  for (int b=0; b<Batch; ++b) {
    float total = partial[b][wave];
    for (int i=1; i<kDownWavesPerRow; ++i) total += partial[b][wave+i];
    y[b*W+row] += bias[row]+total;
  }
}

template<int Batch, Epilogue ep>
void RunBatch(const Matrix& matrix, hipStream_t stream, const float* x, float* y,
              const float* bias=nullptr) {
  static_assert(Batch == 2 || Batch == 4);
  project_w8a32_batch<Batch, ep><<<(matrix.rows+7)/8,256,0,stream>>>(
      reinterpret_cast<const std::uint32_t*>(matrix.w.ptr), matrix.scale.ptr,
      reinterpret_cast<const float4*>(x), y, matrix.rows, matrix.cols, bias);
}

template<int Batch>
void RunBatchDown(const Layer& layer, hipStream_t stream, const float* x, float* y) {
  static_assert(Batch == 2 || Batch == 4);
  project_down_split4_batch<Batch><<<W/kDownRowsPerBlock,kDownWaves*32,0,stream>>>(
      reinterpret_cast<const std::uint32_t*>(layer.down.w.ptr), layer.down.scale.ptr,
      reinterpret_cast<const float4*>(x), y, layer.down_bias.ptr);
}

}  // namespace whisper_turbo::hip_decode
