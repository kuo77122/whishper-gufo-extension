#!/usr/bin/env python3
"""Generate FP32 denominator and reciprocal probes for the upstream cascade."""

import argparse
from pathlib import Path

from cascade_pv_ablation import replace_once


KERNELS = r'''
void probe_zero_sum(float *sum) {
  for (int i = 0; i < lqp; i += 16)
    aie::store_v(sum + i, aie::zeros<float, 16>());
}

void probe_add_sum(float *prior, bfloat16 *factor, float *sum) {
  for (int i = 0; i < lqp; i += 16) {
    const auto r = aie::accum<accfloat, 16>(aie::load_v<16>(factor + i)).to_vector<float>();
    const auto acc = aie::accum<accfloat, 16>(aie::load_v<16>(sum + i));
    aie::store_v(sum + i, aie::mac(acc, aie::load_v<16>(prior + i), r).to_vector<float>());
  }
}

void probe_copy_sum(int offset, const float *source, float *dest) {
  for (int i = 0; i < lqp; i += 16)
    aie::store_v(dest + offset + i, aie::load_v<16>(source + i));
}

void probe_normalize_f32_sum(float *sum, bfloat16 *gp) {
  alignas(32) bfloat16 packed[lqp];
  SET_ROUNDING();
  for (int i = 0; i < lqp; i += 16) {
    const auto acc = aie::accum<accfloat, 16>(aie::load_v<16>(sum + i));
    aie::store_v(packed + i, acc.to_vector<bfloat16>());
  }
  div_gp_sp(packed, gp);
}

// Keep the input/output numerator BF16. Refine the BF16 reciprocal once,
// and round the final scaled output only after multiplying by the FP32 factor.
void probe_normalize_accurate(DENOM_TYPE *sum, bfloat16 *gp) {
  SET_ROUNDING();
  alignas(32) float inv[lqp];
  for (int i = 0; i < lqp; i += 16) {
    const auto denominator = aie::accum<accfloat, 16>(aie::load_v<16>(sum + i));
    const auto seed = aie::inv(denominator.to_vector<bfloat16>());
    const auto x = aie::accum<accfloat, 16>(seed).to_vector<float>();
    const auto correction = aie::sub(aie::broadcast<float, 16>(2.0f),
        aie::mul(x, denominator.to_vector<float>()).to_vector<float>());
    aie::store_v(inv + i, aie::mul(x, correction).to_vector<float>());
  }
  for (int row = 0; row < lqp; ++row) {
    const float scale = inv[row];
    for (int col = 0; col < dv; col += 8) {
      auto *dst = gp + col * lqp + row * 8;
      const auto v = aie::accum<accfloat, 8>(aie::load_v<8>(dst)).to_vector<float>();
      aie::store_v(dst, aie::mul(v, scale).to_vector<bfloat16>());
    }
  }
}

'''


def split_function(code, name):
    start = code.index(f'void {name}(')
    end = code.index('\n}', start) + 2
    return code[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('kernel', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('mode', choices=('sum', 'reciprocal', 'both'))
    args = parser.parse_args()
    fp32_sum = args.mode != 'reciprocal'
    refine = args.mode != 'sum'
    graph = args.graph.read_text()
    kernel = args.kernel.read_text()
    helper = KERNELS.replace('DENOM_TYPE', 'float' if fp32_sum else 'bfloat16')
    if fp32_sum:
        sum_g = split_function(kernel, 'sum_g').replace('void sum_g(bfloat16 *g, bfloat16 *s)',
                                                        'void probe_sum_g(bfloat16 *g, float *s)')
        sum_g = sum_g.replace('bfloat16 *__restrict ps = s;', 'float *__restrict ps = s;')
        sum_g = sum_g.replace('(bfloat16)aie::reduce_add', 'aie::reduce_add')
        softmax = split_function(kernel, 'fused_softmax')
        anchor = '  max_g_bf16(g, r);'
        setup, rest = softmax.split(anchor, 1)
        body = rest.split('#else\n', 1)[1].split('#endif', 1)[0]
        softmax = setup.replace('fused_softmax(', 'probe_softmax_sum(').replace('bfloat16 *sp,', 'float *sp,')
        softmax += '  alignas(32) bfloat16 scratch[lqp];\n' + anchor + '\n'
        softmax += body.replace(', sp);', ', scratch);', 1).replace('32elems(0, sp, r)', '32elems(0, scratch, r)')
        softmax = softmax.replace('sum_g(g, sp);', 'probe_sum_g(g, sp);') + '}\n'
        helper += sum_g + '\n\n' + softmax
        graph = replace_once(graph, '    merge_gp_div=None,\n):', '    merge_gp_div=None,\n    sum_type=bf16,\n    copy_sum=None,\n):')
        for name in ('sp_c', 'st'):
            old = f'{name} = air.alloc([tile_size_q, 1], bf16, scope=h.private())'
            graph = replace_once(graph, old, old.replace('bf16', 'sum_type'))
        graph = replace_once(graph, '        vector_copy(0, st, sp_c)', '        (copy_sum or vector_copy)(0, st, sp_c)')
    kernel = replace_once(kernel, 'void add_gp_g(bfloat16 *gp, bfloat16 *g) {',
                          helper + '\nvoid add_gp_g(bfloat16 *gp, bfloat16 *g) {')
    start = graph.index('def _build_launch_q_in_segment(')
    end = graph.index('\ndef ', start + 1)
    section = graph[start:end]
    normalize = 'probe_normalize_accurate' if refine else 'probe_normalize_f32_sum'
    definitions = f'    norm_probe = air.extern("{normalize}", link_with=KERNEL)\n'
    if fp32_sum:
        definitions += '''    from air.api.types import f32
    if fused_merge:
        raise ValueError("the FP32 denominator probe requires the unfused cascade merge")
    zero_fill_sp = air.extern("probe_zero_sum", link_with=KERNEL)
    accum_sp_r_s = air.extern("probe_add_sum", link_with=KERNEL)
    copy_sum = air.extern("probe_copy_sum", link_with=KERNEL, scalars=[i32])
    fused_softmax = air.extern("probe_softmax_sum", link_with=KERNEL)
'''
        for old, new in (
            ('sp = air.alloc([tile_size_q, 1], bf16, scope=seg.per_core())',
             'sp = air.alloc([tile_size_q, 1], f32, scope=seg.per_core())'),
            ('s_tmp = air.alloc(\n                                        [tile_size_q, 1], bf16, scope=h.private()',
             's_tmp = air.alloc(\n                                        [tile_size_q, 1], f32, scope=h.private()'),
            ('vector_copy(0, s_tmp, sp)', 'copy_sum(0, s_tmp, sp)'),
            ('merge_gp=merge_gp_k,', 'merge_gp=merge_gp_k,\n                                        sum_type=f32, copy_sum=copy_sum,'),
        ):
            section = replace_once(section, old, new)
    section = replace_once(section, '    merge_gp_k =', definitions + '    merge_gp_k =')
    section = replace_once(section, 'div_gp_sp(sp_c, gp_c)', 'norm_probe(sp_c, gp_c)')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'norm.py').write_text(graph[:start] + section + graph[end:])
    (args.output_dir / 'norm.cc').write_text(kernel)


if __name__ == '__main__':
    main()
