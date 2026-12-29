#!/usr/bin/env python3
"""Attribute stock Gufo BFP profile lines to one full Whisper Turbo window."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from xdna2_baseline import NPU_DECODER, NPU_ENCODER


PROFILE = re.compile(r'^bfpgemm: (\d+) jobs, pack ([\d.]+) npu ([\d.]+) unpack ([\d.]+) us$')
STAGES = [('conv1', None), ('conv2', None)] + [
    (operator, layer) for layer in range(32) for operator in ('qkv', 'out', 'ffn_up', 'ffn_down')
] + [('cross_kv', layer) for layer in range(4)]


def read_profile(root):
    request = json.loads((root / 'request.json').read_text())
    proof = request['inference_provenance']
    encoder = proof['audio_encoder']['backend']
    supported = {NPU_ENCODER: 'cascade', 'gufo-bfpgemm+cpu-attention': 'cpu'}
    if request['chunks'] != 1 or request['audio_tokens'] != 1500 or encoder not in supported:
        raise ValueError(f'{root}: expected one full Cascade or CPU-attention encoder window')
    if proof['text_decoder']['backend'] != NPU_DECODER or any(
        not p['execution_verified'] or p['cpu_fallback']
        for p in (proof['audio_encoder'], proof['text_decoder'])
    ):
        raise ValueError(f'{root}: unexpected execution provenance')
    with (root / 'profile.log').open() as file:
        lines = [match.groups() for line in file if (match := PROFILE.fullmatch(line.rstrip('\n')))]
    if len(lines) != len(STAGES):
        raise ValueError(f'{root}: expected {len(STAGES)} BFP calls; found {len(lines)}')
    rows = [dict(run=root.name, variant=supported[encoder], operator=operator, layer=layer,
                 jobs=int(jobs), pack_us=float(pack), start_wait_us=float(npu), unpack_us=float(unpack))
            for (operator, layer), (jobs, pack, npu, unpack) in zip(STAGES, lines, strict=True)]
    return request, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('run', type=Path, nargs='+')
    args = p.parse_args()
    variants = {'cascade': [], 'cpu': []}
    for root in args.run:
        request, rows = read_profile(root)
        variants[rows[0]['variant']].append((request, rows))
    if not all(variants.values()):
        p.error('provide at least one run per attention variant')
    first = variants['cascade'][0][0]
    if any(request['text'] != first['text'] or request.get('segments') != first.get('segments')
           for runs in variants.values() for request, _ in runs):
        raise ValueError('output differs across the profiled requests')
    all_rows = [r for runs in variants.values() for _, rows in runs for r in rows]
    with args.csv.open('x', newline='') as file:
        out = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        out.writeheader()
        out.writerows(all_rows)
    layer_deltas = []
    for layer in range(32):
        by_variant = [median(rows[2 + 4 * layer + 1]['start_wait_us'] for _, rows in variants[k])
                      for k in ('cascade', 'cpu')]
        layer_deltas.append(by_variant[0] - by_variant[1])
    result = dict(out_start_wait_us_delta_cascade_minus_cpu=layer_deltas, out_delta_median_us=median(layer_deltas),
                  out_delta_sum_ms=sum(layer_deltas) / 1000, out_delta_min_us=min(layer_deltas),
                  out_delta_max_us=max(layer_deltas), by_variant={})
    for mode, runs in variants.items():
        result['by_variant'][mode] = {}
        for op in {op for op, _ in STAGES}:
            result['by_variant'][mode][op] = {
                name: median(sum(row[name] for row in rows if row['operator'] == op) for _, rows in runs) / 1000
                for name in ('pack_us', 'start_wait_us', 'unpack_us')}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
