#pragma once

#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace whisper_turbo::hip_decode {

// [rows, inner] times [outputs, inner]^T; BF16 inputs with FP32 accumulation
// and output. Cache the plan before the shape's first execution.
class Bf16Gemm {
 public:
  Bf16Gemm() { Check(hipblasLtCreate(&handle_)); }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;
  ~Bf16Gemm() {
    plans_.clear();
    (void)hipblasLtDestroy(handle_);
  }

  void Run(const void* weight, const void* activation, float* output,
           int rows, int outputs, int inner, hipStream_t stream) {
    const auto& plan = Resolve({rows, outputs, inner});
    constexpr float alpha = 1, beta = 0;
    Check(hipblasLtMatmul(handle_, plan.op, &alpha, weight, plan.weight,
                          activation, plan.activation, &beta, output, plan.output,
                          output, plan.output, &plan.algorithm, nullptr, 0, stream));
  }

 private:
  struct Plan {
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t weight{}, activation{}, output{};
    hipblasLtMatmulPreference_t preference{};
    hipblasLtMatmulAlgo_t algorithm{};
    ~Plan() {
      if (preference) (void)hipblasLtMatmulPreferenceDestroy(preference);
      if (output) (void)hipblasLtMatrixLayoutDestroy(output);
      if (activation) (void)hipblasLtMatrixLayoutDestroy(activation);
      if (weight) (void)hipblasLtMatrixLayoutDestroy(weight);
      if (op) (void)hipblasLtMatmulDescDestroy(op);
    }
  };

  static void Check(hipblasStatus_t status) {
    if (status != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("Whisper hipBLASLt status " + std::to_string(status));
  }

  const Plan& Resolve(std::array<int, 3> shape) {
    const auto found = plans_.find(shape);
    if (found != plans_.end()) return *found->second;
    const auto [rows, outputs, inner] = shape;
    auto p = std::make_unique<Plan>();
    Check(hipblasLtMatmulDescCreate(&p->op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t transpose = HIPBLAS_OP_T;
    Check(hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                           &transpose, sizeof(transpose)));
    Check(hipblasLtMatrixLayoutCreate(&p->weight, HIP_R_16BF, inner, outputs, inner));
    Check(hipblasLtMatrixLayoutCreate(&p->activation, HIP_R_16BF, inner, rows, inner));
    Check(hipblasLtMatrixLayoutCreate(&p->output, HIP_R_32F, outputs, rows, outputs));
    Check(hipblasLtMatmulPreferenceCreate(&p->preference));
    const std::size_t workspace = 0;
    Check(hipblasLtMatmulPreferenceSetAttribute(p->preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace, sizeof(workspace)));
    std::array<hipblasLtMatmulHeuristicResult_t, 5> candidates{};
    int count = 0;
    Check(hipblasLtMatmulAlgoGetHeuristic(handle_, p->op, p->weight, p->activation,
                                          p->output, p->output, p->preference,
                                          candidates.size(), candidates.data(), &count));
    // On the qualified gfx1151 SDK, the earlier candidates are 4–6x
    // slower for Whisper's wide projections. Keep that selection offline.
    if (count == 0) throw std::runtime_error("no hipBLASLt plan for Whisper projection");
    const auto& selected = candidates[std::min(4, count - 1)];
    Check(selected.state);
    if (selected.workspaceSize != 0) throw std::runtime_error("unexpected Whisper GEMM workspace");
    p->algorithm = selected.algo;
    return *plans_.emplace(shape, std::move(p)).first->second;
  }

  hipblasLtHandle_t handle_{};
  std::map<std::array<int, 3>, std::unique_ptr<Plan>> plans_;
};
}  // namespace whisper_turbo::hip_decode
