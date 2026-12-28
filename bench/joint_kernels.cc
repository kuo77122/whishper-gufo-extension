namespace {
constexpr unsigned side = 8;
constexpr float scale = 0.3535533905932737622f; // 1/sqrt(8)

// For Q,K in [-0.5, 0.5], the max-subtracted logits are in [-sqrt(2), 0].
// The degree-12 Taylor polynomial has absolute truncation error below 1.5e-8
// on this interval in exact arithmetic. Float rounding is additional.
float exp_shifted(float x) {
  float p = 1.0f / 479001600.0f;
  p = 1.0f / 39916800.0f + x * p;
  p = 1.0f / 3628800.0f + x * p;
  p = 1.0f / 362880.0f + x * p;
  p = 1.0f / 40320.0f + x * p;
  p = 1.0f / 5040.0f + x * p;
  p = 1.0f / 720.0f + x * p;
  p = 1.0f / 120.0f + x * p;
  p = 1.0f / 24.0f + x * p;
  p = 1.0f / 6.0f + x * p;
  p = 0.5f + x * p;
  p = 1.0f + x * p;
  return 1.0f + x * p;
}

// At least one exponent is exactly 1, so the sum is in [1, 8]. Starting
// at 2/9 bounds the initial relative error by 7/9; each iteration squares
// it in exact arithmetic. This avoids a target runtime division helper.
float reciprocal_sum(float sum) {
  float inverse = 2.0f / 9.0f;
  for (unsigned step = 0; step < 7; ++step)
    inverse *= 2.0f - sum * inverse;
  return inverse;
}
} // namespace

extern "C" void joint_gemm(const float *a, const float *w, float *c) {
  for (unsigned row = 0; row < side; ++row) {
    for (unsigned col = 0; col < side; ++col) {
      float sum = 0.0f;
      for (unsigned k = 0; k < side; ++k)
        sum += a[row * side + k] * w[k * side + col];
      c[row * side + col] = sum;
    }
  }
}

extern "C" void joint_attention(const float *q, const float *k, const float *v,
                                float *y) {
  for (unsigned row = 0; row < side; ++row) {
    float weights[side];
    for (unsigned key = 0; key < side; ++key) {
      float dot = 0.0f;
      for (unsigned feature = 0; feature < side; ++feature)
        dot += q[row * side + feature] * k[key * side + feature];
      weights[key] = dot * scale;
    }

    float maximum = weights[0];
    for (unsigned key = 1; key < side; ++key) {
      if (weights[key] > maximum)
        maximum = weights[key];
    }
    float denominator = 0.0f;
    for (unsigned key = 0; key < side; ++key) {
      weights[key] = exp_shifted(weights[key] - maximum);
      denominator += weights[key];
    }

    const float inverse = reciprocal_sum(denominator);
    for (unsigned key = 0; key < side; ++key)
      weights[key] *= inverse;
    for (unsigned feature = 0; feature < side; ++feature) {
      float sum = 0.0f;
      for (unsigned key = 0; key < side; ++key)
        sum += weights[key] * v[key * side + feature];
      y[row * side + feature] = sum;
    }
  }
}
