#include <aie_api/aie.hpp>

namespace {
constexpr int Tile = 8, Width = 64, Keys = 32, Q = Tile * Width;
constexpr int KeyTiles = Keys / Tile, FeatureTiles = Width / Tile;
constexpr int TailKeys = 1500 % Keys;
using Mmul = aie::mmul<Tile, Tile, Tile, bfloat16, bfloat16, accfloat>;
using F8 = aie::vector<float, Tile>;

// Round x/log(2) to a nearby integer and evaluate exp on the reduced interval.
// Clamp before conversion so the bit construction always gives a normal power of two.
F8 Exp(F8 x) {
  x = aie::max(x, -86.0f);
  const auto z = aie::mul(x, 1.44269504089f).to_vector<float>();
  const auto n = aie::to_fixed<int32>(z);
  const auto r = aie::msc(aie::accum<accfloat, Tile>(x), aie::to_float(n), 0.69314718056f).to_vector<float>();
  auto y = aie::broadcast<float, Tile>(1.0f / 720.0f);
  for (const float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f})
    y = aie::mac(aie::accum<accfloat, Tile>(aie::broadcast<float, Tile>(c)), r, y).to_vector<float>();
  return aie::mul(y, aie::upshift(aie::add(n, 127), 23).cast_to<float>()).to_vector<float>();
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
  for (int k = 0; k < KeyTiles; ++k) {
    Mmul dot;
    for (int f = 0; f < FeatureTiles; ++f)
      dot.mac(aie::load_v<64>(q + f * 64), aie::load_v<64>(kv + (k * FeatureTiles + f) * 64));
    aie::store_v(&score[k][0][0], aie::mul(dot.to_vector<float>(), 0.125f).to_vector<float>());
  }
  if constexpr (Valid != Keys) {
    for (int i = 0; i < Tile; ++i)
      for (int j = Valid; j < Keys; ++j) score[j / Tile][i][j % Tile] = -1.0e20f;
  }

  alignas(32) bfloat16 weights[KeyTiles][Tile][Tile];
  alignas(32) float correction[Tile];
  for (int row = 0; row < Tile; ++row) {
    float maximum = state[Q + row];
    for (int k = 0; k < KeyTiles; ++k) {
      const auto best = aie::reduce_max(aie::load_v<Tile>(score[k][row]));
      if (best > maximum) maximum = best;
    }
    correction[row] = Exp(aie::broadcast<float, Tile>(state[Q + row] - maximum))[0];
    state[Q + row] = maximum;
    auto sum = aie::zeros<float, Tile>();
    for (int k = 0; k < KeyTiles; ++k) {
      auto p = Exp(aie::sub(aie::load_v<Tile>(score[k][row]), maximum));
      if constexpr (Valid != Keys) {
        if (k == KeyTiles - 1) {
          for (int j = Valid % Tile; j < Tile; ++j) p[j] = 0.0f;
        }
      }
      sum = aie::add(sum, p);
      aie::store_v(weights[k][row], aie::accum<accfloat, Tile>(p).to_vector<bfloat16>());
    }
    state[Q + Tile + row] = state[Q + Tile + row] * correction[row] + aie::reduce_add(sum);
  }

  const auto* v = kv + Keys * Width;
  for (int f = 0; f < FeatureTiles; ++f) {
    Mmul partial;
    for (int k = 0; k < KeyTiles; ++k)
      partial.mac(aie::load_v<64>(&weights[k][0][0]), aie::load_v<64>(v + (f * KeyTiles + k) * 64));
    const auto block = partial.to_vector<float>();
    for (int row = 0; row < Tile; ++row) {
      auto* dest = state + row * Width + f * Tile;
      auto total = aie::accum<accfloat, Tile>(block.template extract<Tile>(row));
      total = aie::mac(total, aie::load_v<Tile>(dest), correction[row]);
      aie::store_v(dest, total.to_vector<float>());
    }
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
