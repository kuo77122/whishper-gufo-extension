#!/usr/bin/env python3
"""Keep local cascade PV in FP32; preserve the existing BF16 cascade ABI."""

import argparse
from pathlib import Path


PV_KERNELS = r'''
void probe_zero_pv(float *gp) {
  for (int i = 0; i < lqp * dv; i += 16)
    aie::store_v(gp + i, aie::zeros<float, 16>());
}

void probe_pv(bfloat16 *g, bfloat16 *v, bfloat16 *scale, float *gp) {
  SET_ROUNDING();
  // Keep the upstream PV tiling, BFP products, and BF16 rescale factors.
  // Only the carried partial output stays in FP32 between key chunks.
  for (int row = 0; row < lqp; ++row) {
    for (int col = 0; col < dv; col += 8) {
      auto *block_row = gp + col * lqp + row * 8;
      auto prior = aie::load_v<8>(block_row);
      aie::store_v(block_row, aie::mul(prior, static_cast<float>(scale[row])).to_vector<float>());
    }
  }
  matmul_vectorized_2x2_mmul<bfloat16, float, lqp / 8, lkp / 8, dv / 8,
                             8, 8, 8, false>(g, v, gp);
}

void probe_pack_pv(const float *gp, bfloat16 *out) {
  SET_ROUNDING();
  for (int i = 0; i < lqp * dv; i += 16) {
    aie::accum<accfloat, 16> values(aie::load_v<16>(gp + i));
    aie::store_v(out + i, values.to_vector<bfloat16>());
  }
}

'''


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f'expected one upstream anchor: {anchor!r}')
    return source.replace(anchor, replacement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('kernel', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    kernel = args.kernel.read_text()
    graph = args.graph.read_text()
    anchor = 'void zero_fill_gp_bf16(bfloat16 *c_out) {'
    kernel = replace_once(kernel, anchor, PV_KERNELS + anchor)
    start = graph.index('def _build_launch_q_in_segment(')
    end = graph.index('\ndef ', start + 1)
    section = graph[start:end]
    section = replace_once(section, '    merge_gp_k =', '''    from air.api.types import f32
    pv_zero = air.extern("probe_zero_pv", link_with=KERNEL)
    pv_step = air.extern("probe_pv", link_with=KERNEL)
    pv_pack = air.extern("probe_pack_pv", link_with=KERNEL)
    merge_gp_k =''')
    anchor = '                    gp = air.alloc([tile_size_q, dv], bf16, scope=seg.per_core())'
    # Reuse dead Q storage for the BF16 partial (the schedule requires dk == dv).
    section = replace_once(section, anchor, '                    gp = q_saved\n'
                           '                    gp32 = air.alloc([tile_size_q, dv], f32, scope=seg.per_core())')
    section = replace_once(section, '                                zero_fill_gp(gp)',
                           '                                pv_zero(gp32)')
    section = replace_once(section, '                                    mul_r_gp(r_tmp, gp)\n'
                           '                                    matmul_g_b(g.reshape(g_flat), v_l1, gp)',
                           '                                    pv_step(g.reshape(g_flat), v_l1, r_tmp, gp32)')
    section = replace_once(section, '                                def merge():',
                           '                                pv_pack(gp32, gp)\n\n                                def merge():')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'pv_f32.py').write_text(graph[:start] + section + graph[end:])
    (args.output_dir / 'pv_f32.cc').write_text(kernel)


if __name__ == '__main__':
    main()
