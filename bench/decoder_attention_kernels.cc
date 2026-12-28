#ifdef WHISPER_AIE_VECTOR
#include <aie_api/aie.hpp>
#endif

namespace {
constexpr int features = 64;
constexpr int chunk_keys = 16;
constexpr float scale = 0.125f; // 1/sqrt(64)

// State ABI: max, denominator, 64 unnormalized value sums, next chunk index.
constexpr int maximum_index = 0;
constexpr int denominator_index = 1;
constexpr int sums_index = 2;
constexpr int chunk_index = sums_index + features;

#ifdef WHISPER_AIE_BF16X2
using F32x16 = aie::vector<float, 16>;
using Bf16x16 = aie::vector<bfloat16, 16>;
struct Bf16Pair {
  Bf16x16 hi, lo;
};
Bf16Pair Split(F32x16 v) {
  aie::accum<accfloat, 16> a;
  a.from_vector(v);
  const auto hi = a.to_vector<bfloat16>();
  a.from_vector(hi);
  a.from_vector(aie::sub(v, a.to_vector<float>()));
  return {hi, a.to_vector<bfloat16>()};
}
aie::accum<accfloat, 16> MacSplit(aie::accum<accfloat, 16> acc,
                                  const float* value, Bf16Pair scale) {
  const auto* packed = reinterpret_cast<const bfloat16*>(value);
  const auto hi = aie::load_unaligned_v<16>(packed);
  const auto lo = aie::load_unaligned_v<16>(packed + 16);
  acc = aie::mac(acc, hi, scale.hi);
  acc = aie::mac(acc, hi, scale.lo);
  return aie::mac(acc, lo, scale.hi);
}
#endif

// Softmax only asks for exp(x) at x <= 0. Drop results below the smallest
// normal float; the absolute error from that cutoff is at most 2^-126.
// Reduce to x = n*ln(2) + r, where |r| <= ln(2)/2, and split ln(2) to
// avoid loss of precision in the reduction. The degree-8 Taylor remainder
// is below 3e-10 on the reduced interval, before float rounding.
float exp_shifted(float x) {
  if (x <= -87.33654475f)
    return 0.0f;
  const int n = static_cast<int>(x * 1.4426950408889634f - 0.5f);
  const float nf = static_cast<float>(n);
  const float r = (x - nf * 0.693145751953125f) - nf * 1.428606765330187e-6f;
  float p = 1.0f / 40320.0f;
  p = 1.0f / 5040.0f + r * p;
  p = 1.0f / 720.0f + r * p;
  p = 1.0f / 120.0f + r * p;
  p = 1.0f / 24.0f + r * p;
  p = 1.0f / 6.0f + r * p;
  p = 0.5f + r * p;
  p = 1.0f + r * p;
  p = 1.0f + r * p;
  return __builtin_bit_cast(float, static_cast<unsigned>(n + 127) << 23) * p;
}

// The denominator is in [1, number of valid keys] because one weight is 1.
// Normalize it to [1, 2) by splitting the binary32 exponent. The linear
// seed has relative error <= 1/17 in exact arithmetic; each Newton step
// squares that error. No target division helper is needed.
float reciprocal_sum(float sum) {
  const unsigned bits = __builtin_bit_cast(unsigned, sum);
  const float mantissa =
      __builtin_bit_cast(float, (bits & 0x007fffffu) | 0x3f800000u);
  const float exponent_reciprocal =
      __builtin_bit_cast(float, 0x7f000000u - (bits & 0x7f800000u));
  float inverse = 24.0f / 17.0f - (8.0f / 17.0f) * mantissa;
  for (int step = 0; step < 3; ++step)
    inverse *= 2.0f - mantissa * inverse;
  return inverse * exponent_reciprocal;
}
} // namespace

extern "C" void whisper_attn_init(float *state) {
  state[maximum_index] = -0x1.fffffep127f;
  for (int slot = denominator_index; slot <= chunk_index; ++slot)
    state[slot] = 0.0f;
}

extern "C" void whisper_attn_chunk(const float *q, const float *kv_chunk,
                                   float *state) {
  // Q stores 64 features, the exact total key count, and three padding words.
  const int index = static_cast<int>(state[chunk_index]);
  const int remaining = static_cast<int>(q[features]) - index * chunk_keys;
  const int valid = remaining < chunk_keys ? remaining : chunk_keys;
  state[chunk_index] = static_cast<float>(index + 1);
  if (valid <= 0)
    return;

  // Each FIFO object interleaves a key row and a value row. The last
  // chunk need not contain 16 real keys.
  alignas(64) float weights[chunk_keys]{};
#ifdef WHISPER_AIE_BF16X2
  Bf16Pair query[features / 16];
  for (int feature = 0; feature < features; feature += 16)
    query[feature / 16] = Split(aie::load_unaligned_v<16>(q + feature));
#endif
  const float old_maximum = state[maximum_index];
  float maximum = old_maximum;
  for (int row = 0; row < valid; ++row) {
    const float *key = kv_chunk + row * (2 * features);
#ifdef WHISPER_AIE_BF16X2
    auto partial = aie::zeros<accfloat, 16>();
    for (int feature = 0; feature < features; feature += 16)
      partial = MacSplit(partial, key + feature, query[feature / 16]);
    const float dot = aie::reduce_add(partial.to_vector<float>());
#elif defined(WHISPER_AIE_VECTOR)
    auto partial = aie::zeros<accfloat, 16>();
    for (int feature = 0; feature < features; feature += 16)
      partial = aie::mac(partial, aie::load_unaligned_v<16>(q + feature),
                         aie::load_unaligned_v<16>(key + feature));
    const float dot = aie::reduce_add(partial.to_vector<float>());
#else
    float dot = 0.0f;
    for (int feature = 0; feature < features; ++feature)
      dot += q[feature] * key[feature];
#endif
    const float score = dot * scale;
    weights[row] = score;
    if (score > maximum)
      maximum = score;
  }

  // Rebase both old and new contributions to the same running maximum.
  const float old_scale = exp_shifted(old_maximum - maximum);
  float weight_sum = 0.0f;
  for (int row = 0; row < valid; ++row) {
    weights[row] = exp_shifted(weights[row] - maximum);
    weight_sum += weights[row];
  }
  state[maximum_index] = maximum;
  state[denominator_index] = state[denominator_index] * old_scale + weight_sum;
#ifdef WHISPER_AIE_VECTOR
  const auto factor = aie::broadcast<float, 16>(old_scale);
#ifdef WHISPER_AIE_BF16X2
  alignas(32) bfloat16 weights_hi[chunk_keys], weights_lo[chunk_keys];
  const auto split = Split(aie::load_v<16>(weights));
  aie::store_v(weights_hi, split.hi);
  aie::store_v(weights_lo, split.lo);
#endif
  for (int feature = 0; feature < features; feature += 16) {
    auto* sum = state + sums_index + feature;
    auto partial = aie::mul(aie::load_unaligned_v<16>(sum), factor);
    for (int row = 0; row < valid; ++row) {
      const float* value = kv_chunk + row * (2 * features) + features;
#ifdef WHISPER_AIE_BF16X2
      partial = MacSplit(partial, value + feature, {aie::broadcast<bfloat16, 16>(weights_hi[row]),
                                                    aie::broadcast<bfloat16, 16>(weights_lo[row])});
#else
      partial = aie::mac(partial, aie::load_unaligned_v<16>(value + feature),
                         aie::broadcast<float, 16>(weights[row]));
#endif
    }
    aie::store_unaligned_v(sum, partial.to_vector<float>());
  }
#else
  for (int feature = 0; feature < features; ++feature) {
    float value_sum = 0.0f;
    for (int row = 0; row < valid; ++row) {
      const float *value = kv_chunk + row * (2 * features) + features;
      value_sum += weights[row] * value[feature];
    }
    state[sums_index + feature] = state[sums_index + feature] * old_scale + value_sum;
  }
#endif
}

extern "C" void whisper_attn_finish(const float *state, float *out) {
  const float inverse = reciprocal_sum(state[denominator_index]);
  for (int feature = 0; feature < features; ++feature)
    out[feature] = state[sums_index + feature] * inverse;
}
