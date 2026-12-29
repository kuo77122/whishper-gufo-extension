#include <gufo/ext/experimental/npu.hpp>
#include "cascade_encoder_attention.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace npu = gufo::npu;
namespace host = npu::host;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;
constexpr int kRows = 1500, kWidth = 1280, kHidden = 5120;

std::vector<float> Read(const Path& path, std::size_t count) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
  if (!in || in.tellg() != bytes)
    throw std::runtime_error("missing or wrong-sized fixture: " + path.string());
  std::vector<float> data(count);
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(data.data()), bytes))
    throw std::runtime_error("failed reading fixture: " + path.string());
  return data;
}

// Use the caller's LP64 CBLAS library; no dependency on a particular distro's
// BLAS SONAME or need to pull its development headers into the NPU build.
class Reference {
 public:
  explicit Reference(const char* library) : module_(dlopen(library, RTLD_NOW | RTLD_LOCAL)) {
    if (!module_) throw std::runtime_error(dlerror());
    sgemm_ = reinterpret_cast<Sgemm>(dlsym(module_, "cblas_sgemm"));
    if (!sgemm_) {
      dlclose(module_);
      throw std::runtime_error("LP64 CBLAS library must export cblas_sgemm");
    }
  }
  ~Reference() { dlclose(module_); }
  Reference(const Reference&) = delete;
  Reference& operator=(const Reference&) = delete;
  void Run(int n, int k, const float* x, const float* w, float* y) const {
    constexpr int row_major = 101, no_trans = 111, trans = 112;
    sgemm_(row_major, no_trans, trans, kRows, n, k, 1, x, k, w, k, 0, y, n);
  }

 private:
  using Sgemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                         const float*, int, float, float*, int);
  void* module_;
  Sgemm sgemm_;
};

void Add(float* dst, int width, std::span<const float> bias, const float* skip = nullptr) {
  host::ParallelFor(kRows, 32, [&](std::size_t lo, std::size_t hi) {
    for (std::size_t row = lo; row < hi; ++row)
      for (int j = 0; j < width; ++j) {
        const auto i = row * width + j;
        dst[i] += bias[j] + (skip ? skip[i] : 0.0f);
      }
  });
}

struct Shape {
  const char* name;
  int n, k, id;
  std::span<const float> input, weights;
};

double Micros(Clock::time_point from) {
  return std::chrono::duration<double, std::micro>(Clock::now() - from).count();
}

void Measure(const Shape& s, npu::BfpGemm& gemm, const Reference& ref, int repeats) {
  const auto count = std::size_t(kRows) * s.n;
  std::vector<float> fp32(count), baseline(count), reused(count);
  ref.Run(s.n, s.k, s.input.data(), s.weights.data(), fp32.data());
  gemm.Run(s.id, s.input.data(), kRows, baseline.data());
  double squared = 0, signal = 0, max_abs = 0, max_ref = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(fp32[i]) || !std::isfinite(baseline[i]))
      throw std::runtime_error("nonfinite GEMM output");
    const double diff = double(baseline[i]) - fp32[i];
    squared += diff * diff;
    signal += double(fp32[i]) * fp32[i];
    max_abs = std::max(max_abs, std::abs(diff));
    max_ref = std::max(max_ref, std::abs(double(fp32[i])));
  }
  const auto relative_l2 = std::sqrt(squared / signal);
  std::fprintf(stderr, "accuracy %s M=%d N=%d K=%d rel_l2=%.9g max_abs=%.9g ref_peak=%.9g\n",
               s.name, kRows, s.n, s.k, relative_l2, max_abs, max_ref);
  if (!(relative_l2 < 0.03 && max_abs < 0.06 * max_ref))
    throw std::runtime_error("BFP result outside reference tolerance");

  // Retain a ring of input and output allocations so consecutive fresh
  // addresses cannot collapse to malloc reusing the same allocation. BOs and
  // weights are resident in BOTH cases. Allocation, copies and comparisons
  // are outside the timed interval; the fresh condition includes cache effects.
  constexpr int ring = 3;
  std::array<std::vector<float>, ring> fresh_input, fresh_output;
  for (int i = -4; i < repeats; ++i) {
    if (i >= 0) {
      const auto slot = i % ring;
      std::vector<float>(s.input.begin(), s.input.end()).swap(fresh_input[slot]);
      std::vector<float>(count).swap(fresh_output[slot]);
    }
    for (int j = 0; j < (i < 0 ? 1 : 2); ++j) {
      const bool fresh = i >= 0 && (i % 2 != j);
      const char* mode = i < 0 ? "warmup" : fresh ? "fresh_host" : "persistent_host";
      const auto* x = fresh ? fresh_input[i % ring].data() : s.input.data();
      auto* y = fresh ? fresh_output[i % ring].data() : reused.data();
      std::fill_n(y, count, std::nanf(""));
      std::fprintf(stderr, "sample %s %s %d\n", s.name, mode, i);
      const auto from = Clock::now();
      gemm.Run(s.id, x, kRows, y);
      const auto wall = Micros(from);
      if (std::memcmp(y, baseline.data(), count * sizeof(float)) != 0)
        throw std::runtime_error("isolated run differs bitwise from same-shape BFP baseline");
      std::fprintf(stderr, "sample_end wall_us=%.3f\n", wall);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 7 || (std::string_view(argv[6]) != "profile" && std::string_view(argv[6]) != "wall")) {
      std::cerr << "usage: xdna2_gemm_roofline FIXTURE CASCADE_DESIGN LP64_BLAS REPEATS POOL_SHARES profile|wall\n";
      return 2;
    }
    const int repeats = std::stoi(argv[4]), pools = std::stoi(argv[5]);
    if (repeats < 1 || pools < 1) throw std::runtime_error("expected positive repetitions and pool shares");
    if ((std::string_view(argv[6]) == "profile" ? setenv("GUFO_NPU_PROFILE", "1", 1)
                                                 : unsetenv("GUFO_NPU_PROFILE")) != 0)
      throw std::runtime_error("could not set profiling mode");
    const Reference reference(argv[3]);
    const Path fixture = argv[1];
    constexpr auto elements = std::size_t(kRows) * kWidth;
    const auto x = Read(fixture / "x.f32", elements);
    const auto qkv_w = Read(fixture / "qkv_w.f32", 3 * kWidth * kWidth);
    const auto out_w = Read(fixture / "out_w.f32", kWidth * kWidth);
    const auto up_w = Read(fixture / "up_w.f32", kHidden * kWidth);
    const auto down_w = Read(fixture / "down_w.f32", kWidth * kHidden);
    const auto norm = [&](const char* w, const char* b, const float* input, float* output) {
      host::LayerNormRows(input, output, kRows, kWidth, Read(fixture / w, kWidth).data(),
                          Read(fixture / b, kWidth).data(), 1e-5f);
    };
    host::SharePool pool(0, static_cast<unsigned>(pools));
    auto device = npu::Device::Open();
    auto gemm = npu::BfpGemm::Open(device, npu::FindDesign("bfpgemm"), std::size_t(64) << 20);
    const auto q_w = std::span(qkv_w).first(kWidth * kWidth);
    const int q_id = gemm.Upload(kWidth, kWidth, q_w);
    const int qkv_id = gemm.Upload(3 * kWidth, kWidth, qkv_w);
    const int out_id = gemm.Upload(kWidth, kWidth, out_w);
    const int up_id = gemm.Upload(kHidden, kWidth, up_w);
    const int down_id = gemm.Upload(kWidth, kHidden, down_w);
    std::vector<float> norm1(elements), norm2(elements), attention(elements), hidden(std::size_t(kRows) * kHidden);
    {
      // Replay the production prefix once, outside measurements, to capture
      // the first layer's actual inputs at each isolated GEMM boundary.
      std::vector<float> qkv(3 * elements), state(elements);
      norm("ln1_w.f32", "ln1_b.f32", x.data(), norm1.data());
      gemm.Run(qkv_id, norm1.data(), kRows, qkv.data());
      Add(qkv.data(), 3 * kWidth, Read(fixture / "qkv_b.f32", 3 * kWidth));
      {
        whisper_turbo::CascadeEncoderAttention cascade(device, argv[2]);
        cascade.RunProfiled(qkv.data(), attention.data());
      }
      gemm.Run(out_id, attention.data(), kRows, state.data());
      Add(state.data(), kWidth, Read(fixture / "out_b.f32", kWidth), x.data());
      norm("ln2_w.f32", "ln2_b.f32", state.data(), norm2.data());
      gemm.Run(up_id, norm2.data(), kRows, hidden.data());
      host::ActivateRows(hidden.data(), kRows, kHidden, Read(fixture / "up_b.f32", kHidden).data(),
                         host::Activation::kGeluErf);
    }
    for (const auto& shape : {Shape{"q", kWidth, kWidth, q_id, norm1, q_w},
                              Shape{"qkv", 3 * kWidth, kWidth, qkv_id, norm1, qkv_w},
                              Shape{"out", kWidth, kWidth, out_id, attention, out_w},
                              Shape{"fc1", kHidden, kWidth, up_id, norm2, up_w},
                              Shape{"fc2", kWidth, kHidden, down_id, hidden, down_w}})
      Measure(shape, gemm, reference, repeats);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "xdna2_gemm_roofline: " << e.what() << '\n';
    return 1;
  }
}
