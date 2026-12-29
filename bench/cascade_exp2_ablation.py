#!/usr/bin/env python3
"""Generate a diagnostic MLIR-AIR microkernel with a more accurate exp2."""

import argparse
from pathlib import Path


EXP2 = r'''
// Range reduction followed by a degree-4 approximation on [-0.5, 0.5].
static __attribute__((noinline)) aie::vector<bfloat16, 16>
probe_exp2(aie::vector<float, 16> x) {
  const auto keep = aie::ge(x, -126.0f);
  x = aie::max(x, -126.0f);
  const auto rounded = aie::add(x, 12582912.0f);
  const auto n = aie::sub(rounded.cast_to<int32_t>(), 0x4b400000);
  const auto f = aie::sub(x, aie::sub(rounded, 12582912.0f));
  const auto power = aie::upshift(aie::add(n, 127), 23).cast_to<float>();
  auto p = aie::accum<accfloat, 16>(aie::broadcast<float, 16>(0.055504109f));
  p = aie::mac(p, f, 0.009618129f);
  const auto horner = [&](float c, aie::accum<accfloat, 16> tail) {
    return aie::mac(aie::accum<accfloat, 16>(aie::broadcast<float, 16>(c)), f,
                    tail.to_vector<float>());
  };
  p = horner(0.240226507f, p);
  p = horner(0.693147181f, p);
  p = horner(1.0f, p);
  const auto value = aie::mul(p.to_vector<float>(), power).to_vector<bfloat16>();
  return aie::select(aie::zeros<bfloat16, 16>(), value, keep);
}

'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('scope', choices=('rebase', 'local', 'cascade', 'weights', 'both'))
    parser.add_argument('--square-weights', action='store_true',
                        help='evaluate weights as exp2(x/2) squared using the hardware exp2')
    args = parser.parse_args()
    if args.square_weights and args.scope not in ('weights', 'both'):
        parser.error('--square-weights requires a weight ablation')
    code = args.source.read_text()
    if args.scope in ('rebase', 'local', 'cascade', 'both'):
        old = 'aie::exp2<bfloat16>(aie::mul(diff, log2e_vec).to_vector<float>())'
        if code.count(old) != 1:
            parser.error('expected one upstream rebase exponent call')
        accurate = old.replace('aie::exp2<bfloat16>', 'probe_exp2')
        if args.scope in ('local', 'cascade'):
            start = code.index('void exp_up_minus_u(')
            end = code.index('\nvoid mul_r_gp(', start)
            original = code[start:end]
            if old not in original:
                parser.error('expected the exponent call inside exp_up_minus_u')
            local = original.replace('exp_up_minus_u(', 'probe_local_rebase(', 1)
            cascade = original
            if args.scope == 'local':
                local = local.replace(old, accurate)
            else:
                cascade = cascade.replace(old, accurate)
            code = code[:start] + cascade + local + code[end:]
            call = 'exp_up_minus_u(up, r, sp);'
            if code.count(call) != 2:
                parser.error('expected local rebase calls in both fused_softmax branches')
            code = code.replace(call, 'probe_local_rebase(up, r, sp);')
        else:
            code = code.replace(old, accurate)
    if args.scope in ('weights', 'both'):
        for lane in ('lo', 'hi'):
            fn = 'probe_square_exp2' if args.square_weights else 'probe_exp2'
            old = f'aie::exp2<bfloat16>(aie::mul({lane}, log2e_vec16).to_vector<float>())'
            if code.count(old) != 2:
                parser.error('expected two upstream weight exponent calls per lane')
            code = code.replace(old, old.replace('aie::exp2<bfloat16>', fn))
    anchor = 'constexpr int exp_col_chunk(int n)'
    if code.count(anchor) != 1:
        parser.error('expected the upstream exp_col_chunk helper')
    square = r'''
static inline aie::vector<bfloat16, 16> probe_square_exp2(aie::vector<float, 16> x) {
  const auto half = aie::exp2<bfloat16>(aie::mul(x, 0.5f).to_vector<float>());
  return aie::mul(half, half).to_vector<bfloat16>();
}
'''
    helper = '' if args.square_weights and args.scope == 'weights' else EXP2
    args.output.write_text(code.replace(anchor, helper + (square if args.square_weights else '') + anchor))


if __name__ == '__main__':
    main()
