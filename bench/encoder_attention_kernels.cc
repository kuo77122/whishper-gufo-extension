#include <aie_api/aie.hpp>

namespace {
constexpr int Tile = 8, Width = 64, Keys = 128, Q = Tile * Width;
constexpr int KeyTiles = Keys / Tile, FeatureTiles = Width / Tile;
constexpr int TailKeys = 1500 % Keys;
using Mmul = aie::mmul<Tile, Tile, Tile, bfloat16, bfloat16, accfloat>;

constexpr float ScoreScale = 0.180336880111f;  // log2(e) / sqrt(HeadWidth)
alignas(32) constexpr bfloat16 Identity[64] = {
    1,0,0,0,0,0,0,0, 0,1,0,0,0,0,0,0, 0,0,1,0,0,0,0,0, 0,0,0,1,0,0,0,0,
    0,0,0,0,1,0,0,0, 0,0,0,0,0,1,0,0, 0,0,0,0,0,0,1,0, 0,0,0,0,0,0,0,1};

// Rebasing multiplies everything accumulated for earlier key blocks. The
// hardware exp2 approximation is fine for individual weights on the probe
// fixtures, but its error is amplified when used for this common factor.
__attribute__((noinline)) aie::vector<float, Tile> Rebase(aie::vector<float, Tile> delta) {
  const auto x = aie::max(delta, -126.0f);
  const auto n = aie::to_fixed<int32_t>(aie::add(x, -0.5f));
  const auto f = aie::sub(x, aie::to_float(n));
  const auto power = aie::upshift(aie::add(n, 127), 23).cast_to<float>();
  const auto p1 = aie::mac(aie::accum<accfloat, Tile>(aie::broadcast<float, Tile>(0.240226507f)),
                           f, 0.055504109f).to_vector<float>();
  const auto p2 = aie::mac(aie::accum<accfloat, Tile>(aie::broadcast<float, Tile>(0.693147181f)),
                           f, p1).to_vector<float>();
  const auto p = aie::mac(aie::accum<accfloat, Tile>(aie::broadcast<float, Tile>(1.0f)),
                          f, p2).to_vector<float>();
  const auto factor = aie::mul(p, power).to_vector<bfloat16>();
  return aie::accum<accfloat, Tile>(factor).to_vector<float>();
}

struct Block {
  v64bfp16ebs8 hi, lo;
};

Block Split(aie::vector<bfloat16, 64> value, v64bfp16ebs8 unit) {
  const aie::accum<accfloat, 64> exact(value);
  const auto hi = ::to_v64bfp16ebs8(exact);
  const aie::accum<accfloat, 64> rounded(::mul_8x8_8x8T(hi, unit));
  return {hi, ::to_v64bfp16ebs8(aie::sub(exact, rounded))};
}

float Reciprocal(float sum) {
  const unsigned bits = __builtin_bit_cast(unsigned, sum);
  const float m = __builtin_bit_cast(float, (bits & 0x7fffffu) | 0x3f800000u);
  float y = 24.0f / 17.0f - (8.0f / 17.0f) * m;
  for (int i = 0; i < 3; ++i) y *= 2.0f - m * y;
  return y * __builtin_bit_cast(float, 0x7f000000u - (bits & 0x7f800000u));
}

template <int Valid>
void Attend(const bfloat16* q, const bfloat16* kv, float* state) {
  alignas(32) float score[KeyTiles][Tile][Tile];
  const auto unit = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(Identity)));
  for (int k = 0; k < KeyTiles; ++k) {
    Mmul dot;
    for (int f = 0; f < FeatureTiles; ++f)
      dot.mac(aie::load_v<64>(q + f * 64), aie::load_v<64>(kv + (k * FeatureTiles + f) * 64));
    aie::store_v(&score[k][0][0], aie::mul(dot.to_vector<float>(), ScoreScale).to_vector<float>());
  }
  if constexpr (Valid != Keys) {
    for (int i = 0; i < Tile; ++i)
      for (int j = Valid; j < Keys; ++j) score[j / Tile][i][j % Tile] = -1.0e20f;
  }

  alignas(32) bfloat16 weights[KeyTiles][Tile][Tile];
  alignas(32) float delta[Tile], correction[Tile];
  bool unchanged = true;
  for (int row = 0; row < Tile; ++row) {
    const float previous = state[Q + row];
    float maximum = previous;
    for (int k = 0; k < KeyTiles; ++k) {
      const auto best = aie::reduce_max(aie::load_v<Tile>(score[k][row]));
      if (best > maximum) maximum = best;
    }
    delta[row] = previous - maximum;
    unchanged &= previous == maximum;
    state[Q + row] = maximum;
    // exp2 returns BF16, the same precision consumed by the value GEMM.
    // Use those same weights for the FP32 denominator.
    auto sum = aie::zeros<float, 2 * Tile>();
    for (int k = 0; k < KeyTiles; k += 2) {
      auto scores = aie::concat(aie::load_v<Tile>(score[k][row]), aie::load_v<Tile>(score[k + 1][row]));
      auto p = aie::exp2(aie::max(aie::sub(scores, maximum), -126.0f));
      if constexpr (Valid != Keys) {
        if (k * Tile + 2 * Tile > Valid)
          for (int j = (Valid > k * Tile ? Valid - k * Tile : 0); j < 2 * Tile; ++j)
            p[j] = bfloat16(0.0f);
      }
      aie::store_v(weights[k][row], p.extract<Tile>(0));
      aie::store_v(weights[k + 1][row], p.extract<Tile>(1));
      sum = aie::add(sum, aie::accum<accfloat, 2 * Tile>(p).to_vector<float>());
    }
    correction[row] = aie::reduce_add(sum);
  }
  const auto rebased = unchanged ? aie::broadcast<float, Tile>(1.0f)
      : Rebase(aie::load_v<Tile>(delta));
  auto denominator = aie::accum<accfloat, Tile>(aie::load_v<Tile>(correction));
  denominator = aie::mac(denominator, aie::load_v<Tile>(state + Q + Tile), rebased);
  aie::store_v(state + Q + Tile, denominator.to_vector<float>());
  aie::store_v(correction, rebased);

  const auto* v = kv + Keys * Width;
  for (int f = 0; f < FeatureTiles; ++f) {
    auto partial = aie::zeros<accfloat, 64>();
    for (int k = 0; k < KeyTiles; ++k) {
      const auto p = aie::load_v<64>(&weights[k][0][0]);
      const auto value = aie::load_v<64>(v + (f * KeyTiles + k) * 64);
      // Recover the first-order residual of each operand lost to BFP's shared
      // exponent. The product of the two small residuals is omitted.
      const auto a = Split(p, unit);
      const auto b = Split(aie::transpose(value, Tile, Tile), unit);
      partial = ::mac_8x8_8x8T_conf(a.hi, b.lo, partial, 0, 0, 0);
      partial = ::mac_8x8_8x8T_conf(a.hi, b.hi, partial, 0, 0, 0);
      partial = ::mac_8x8_8x8T_conf(a.lo, b.hi, partial, 0, 0, 0);
    }
    const auto block = partial.to_vector<float>();
    aie::Utils::unroll_times<Tile>([&](auto row) {
      auto* dest = state + row * Width + f * Tile;
      const auto x = block.template extract<Tile>(row);
      const auto previous = aie::load_v<Tile>(dest);
      const auto total = unchanged ? aie::add(x, previous)
          : aie::mac(aie::accum<accfloat, Tile>(x), previous, correction[row]).template to_vector<float>();
      aie::store_v(dest, total);
    });
  }
}
}  // namespace

extern "C" void encoder_attention_begin(float* state) {
  for (int i = 0; i < Q; i += Tile) aie::store_v(state + i, aie::zeros<float, Tile>());
  aie::store_v(state + Q, aie::broadcast<float, Tile>(-1.0e20f));
  aie::store_v(state + Q + Tile, aie::zeros<float, Tile>());
}

extern "C" void encoder_attention_step(const bfloat16* q, const bfloat16* kv, float* state) {
  Attend<Keys>(q, kv, state);
}

extern "C" void encoder_attention_tail(const bfloat16* q, const bfloat16* kv, float* state) {
  Attend<TailKeys>(q, kv, state);
}

extern "C" void encoder_attention_finish(const float* state, float* out) {
  for (int row = 0; row < Tile; ++row) {
    const float inverse = Reciprocal(state[Q + Tile + row]);
    for (int f = 0; f < Width; f += Tile) {
      const auto i = row * Width + f;
      aie::store_v(out + i, aie::mul(aie::load_v<Tile>(state + i), inverse).to_vector<float>());
    }
  }
}
