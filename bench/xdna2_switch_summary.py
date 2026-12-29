#!/usr/bin/env python3
"""Summarize checked switch-matrix CSV, BFP dispatch traces, and the 32-layer replay."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def fields(line):
    return dict(field.split('=', 1) for field in line.split()[1:])


def stats(values):
    values = sorted(values)
    return dict(n=len(values), p50=round(median(values), 3),
                p95=round(values[math.ceil(len(values) * .95) - 1], 3))


def metrics(rows):
    return {key: stats([float(row[key]) for row in rows])
            for key in rows[0] if key.endswith(('_us', '_ms')) and rows[0][key]}


def matrix(path):
    traces = {}
    seq = None
    with path.with_suffix('.err').open() as file:
        for line in file:
            if line.startswith('switch_begin '):
                seq = int(fields(line)['seq'])
            elif seq is not None and line.startswith('roof_dispatch '):
                if seq in traces:
                    raise ValueError(f'{path}: more than one BFP dispatch for seq {seq}')
                traces[seq] = fields(line)

    groups = defaultdict(list)
    with path.open(newline='') as file:
        for seq, row in enumerate(csv.DictReader(file)):
            if int(row['seq']) != seq or row['bitwise_equal'] != '1':
                raise ValueError(f'{path}: missing dispatch or numerical failure at seq {seq}')
            dispatch = traces.pop(seq, None)
            if (row['op'] == 'B') != (dispatch is not None):
                raise ValueError(f'{path}: missing or unexpected BFP dispatch at seq {seq}')
            if dispatch:
                row.update(dispatch)
            label = '/'.join(row[key] for key in ('scenario', 'arm', 'position', 'op'))
            if row['scenario'] == 'S06' and row['position'] == '2':
                label += '/' + row['requested_delay_us']
            # Position 1 has an uncontrolled predecessor from the prior trial.
            if row['position'] != '1':
                groups[label].append(row)
    if traces or not groups:
        raise ValueError(f'{path}: incomplete matrix log')
    return {label: metrics(groups[label]) for label in sorted(groups)}


def stack(path):
    stages = defaultdict(list)
    traces = defaultdict(dict)
    key = stage = None
    with path.open() as file:
        for line in file:
            if line.startswith('stack_stage '):
                field = fields(line)
                key = int(field['pass']), int(field['layer'])
                stage = field['stage']
                stages[key].append(stage)
            elif line.startswith(('roof_dispatch ', 'stack_attention ')):
                if key is None or stage in traces[key]:
                    raise ValueError(f'{path}: missing stage or multiple dispatches at {key} {stage}')
                traces[key][stage] = fields(line)

    original = ['qkv', 'attention', 'out', 'fc1', 'fc2']
    replay = ['qkv', 'attention', 'out', 'out_repeat', 'out_exact', 'fc1', 'fc2']
    with path.with_suffix('.out').open() as file:
        checked = {int(fields(line)['pass']): fields(line) for line in file if line.startswith('stack_check ')}
    passes = sorted({p for p, _ in stages})
    if (not checked or passes != list(range(len(passes))) or set(checked) != set(passes[1:])
            or any(row['final_bitwise_equal'] != '1' or row['out_repeats'] != '32' for row in checked.values())
            or set(stages) != {(p, i) for p in passes for i in range(32)}):
        raise ValueError(f'{path}: incomplete or failing stack checks')
    out = {}
    for p in passes:
        for i in range(32):
            want = replay if p else original
            if stages[p, i] != want or traces[p, i].keys() != set(want) - {'out_exact'}:
                raise ValueError(f'{path}: wrong chronology at pass {p} layer {i}')
        d = {stage: metrics([traces[p, i][stage] for i in range(32)])
             for stage in (replay if p else original) if stage != 'out_exact'}
        if p:
            delta = {i: round(float(traces[p, i]['out']['wait_us'])
                              - float(traces[p, i]['out_repeat']['wait_us']), 3) for i in range(32)}
            d['matched_out_delta_us'] = dict(**stats(list(delta.values())), sum=round(sum(delta.values()), 3),
                                             positive_layers=sum(x > 0 for x in delta.values()), by_layer=delta)
        out[p] = d
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix_csv', type=Path, nargs='+')
    parser.add_argument('--stack', type=Path)
    args = parser.parse_args()
    result = {'matrices': {f.name: matrix(f) for f in args.matrix_csv}}
    if args.stack:
        result['stack'] = stack(args.stack)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
