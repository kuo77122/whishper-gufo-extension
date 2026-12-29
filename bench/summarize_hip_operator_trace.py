#!/usr/bin/env python3
"""Attribute rocprofv3 CSV traces to the operators of the pure HIP Whisper path."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Event:
    name: str
    start: int
    end: int
    stream: int

    @property
    def ms(self):
        return (self.end - self.start) / 1e6


def read_events(path, name):
    with path.open(newline='') as file:
        return sorted((Event(r[name], int(r['Start_Timestamp']), int(r['End_Timestamp']), int(r['Stream_Id']))
                       for r in csv.DictReader(file)), key=lambda e: e.start)


# Expected submission order from ResidentEncoder, GpuPrefill, and ResidentDecoder.
CONV = [(f'encoder.conv{n}.{op}', kernel) for n in (1, 2)
        for op, kernel in (('gather', 'gather'), ('gemm', 'gemm'), ('epilogue', 'conv_epilogue'))]
ENCODER_LAYER = [(f'encoder.{op}', kernel) for op, kernel in (
    ('layer_norm', 'norm_rows'), ('qkv_gemm', 'gemm'), ('qkv_pack', 'pack_qkv'),
    ('attention', 'flash64'), ('attention_as_bf16', 'as_bf16'), ('out_gemm', 'gemm'),
    ('residual', 'residual'), ('layer_norm', 'norm_rows'), ('ffn_up', 'gemm'),
    ('gelu', 'gelu_bf16'), ('ffn_down', 'gemm'), ('residual', 'residual'))]
ENCODER = CONV + ENCODER_LAYER * 32 + [('encoder.final_norm', 'norm_rows')]
PREFILL = [('prefill.as_bf16', 'as_bf16')] + [('prefill.cross_kv', 'gemm'), ('prefill.bias', 'cross_bias')] * 4
DECODER_LAYER = [(f'decoder.{op}', kernel) for op, kernel in (
    ('layer_norm', 'layer_norm'), ('self_qkv', 'project_w8a32'), ('update_self_kv', 'update_self'),
    ('self_attention', 'attention<false>'), ('self_out', 'project_w8a32'), ('bias_residual', 'add_bias'),
    ('layer_norm', 'layer_norm'), ('cross_q', 'project_w8a32'), ('bias_residual', 'add_bias'),
    ('cross_attention', 'attention<true>'), ('cross_merge', 'merge_cross'),
    ('cross_out', 'project_w8a32'), ('bias_residual', 'add_bias'), ('layer_norm', 'layer_norm'),
    ('ffn_up', 'project_w8a32'), ('gelu', 'bias_gelu'), ('ffn_down', 'project_w8a32'),
    ('bias_residual', 'add_bias'))]
DECODER = DECODER_LAYER * 4 + [('decoder.final_norm', 'layer_norm'), ('decoder.vocab', 'project_w8a32')]


def is_kernel(event, kernel):
    return event.name.startswith('Cijk_') if kernel == 'gemm' else (
        f'::hip_decode::{kernel}(' in event.name or f'::hip_decode::{kernel}<' in event.name)


def checked_ops(events, spec):
    for i, ((label, kernel), event) in enumerate(zip(spec, events, strict=True)):
        if not is_kernel(event, kernel):
            raise ValueError(f'operator {i}: expected {label} ({kernel}), got {event.name}')
        yield label, event


def active_ms(events):
    # Copy events and the runtime's copy-buffer kernels may overlap.
    total = end = 0
    for event in sorted(events, key=lambda e: e.start):
        total += max(0, event.end - max(end, event.start))
        end = max(end, event.end)
    return total / 1e6


def window_ops(kernels, copies, runtime, at, stop):
    events = kernels[at:stop]
    stream = events[0].stream
    if any(e.stream != stream for e in events):
        raise ValueError('expected all operators of a window on one HIP stream')
    split = len(ENCODER) + len(PREFILL)
    token_events = events[split:]
    if not token_events or len(token_events) % len(DECODER):
        raise ValueError('trace did not contain complete decoder steps')
    steps = len(token_events) // len(DECODER)
    ops = list(checked_ops(events, ENCODER + PREFILL + DECODER * steps))
    first, last = events[0].start, events[-1].end
    same_stream = [e for e in copies if e.stream == stream]
    reads = [e for e in same_stream if e.name == 'MEMORY_COPY_DEVICE_TO_HOST']
    uploads = [e for e in same_stream if e.name == 'MEMORY_COPY_HOST_TO_DEVICE']
    mel = bisect_right([e.end for e in uploads], first) - 1
    if mel < 0 or first - uploads[mel].end > 1000000:
        raise ValueError('missing log-mel upload before first encoder operator')
    read_at = bisect_left([e.start for e in reads], token_events[0].start)
    logits = reads[read_at:read_at + steps]
    if len(logits) != steps:
        raise ValueError('missing logits copies')
    for i, copy in enumerate(logits):
        vocab = token_events[(i + 1) * len(DECODER) - 1]
        if (copy.start < vocab.end or
                (i + 1 < steps and copy.end > token_events[(i + 1) * len(DECODER)].start)):
            raise ValueError('logits copy not between matching decoder steps')
    if logits[-1].end < last or (stop < len(kernels) and logits[-1].end > kernels[stop].start):
        raise ValueError('last logits copy outside its window')
    ops.append(('copy.mel_h2d', uploads[mel]))
    ops.extend(('copy.logits_d2h', copy) for copy in logits)
    ops.extend(('copy.runtime_kernel', e) for e in runtime
               if e.stream == stream and uploads[mel].start <= e.start < logits[-1].end)
    span = (logits[-1].end - uploads[mel].start) / 1e6
    active = active_ms(e for _, e in ops)
    return ops, {
        'encoder_span_ms': (events[len(ENCODER) - 1].end - uploads[mel].start) / 1e6,
        'prefill_span_ms': (events[split - 1].end - events[len(ENCODER)].start) / 1e6,
        'token_span_ms': (logits[-1].end - token_events[0].start) / 1e6,
        'gpu_span_ms': span,
        'gpu_active_ms': active,
        'no_traced_gpu_work_inside_span_ms': span - active,
    }, steps


def stats(values):
    ordered = sorted(values)
    return {'p50': median(ordered), 'p95': ordered[math.ceil(0.95 * len(ordered)) - 1]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kernel_csv', type=Path)
    p.add_argument('copy_csv', type=Path)
    p.add_argument('cli_json', type=Path, help='matching Gufo --format json output')
    args = p.parse_args()
    cli = json.loads(args.cli_json.read_text())
    proof = cli['inference_provenance']
    for stage, backend in [('audio_encoder', 'hip-bf16-gemm+flash64'),
                           ('text_decoder', 'hip-bf16-prefill+w8a32-decode')]:
        if (proof[stage]['backend'] != backend or not proof[stage]['execution_verified'] or
                proof[stage]['cpu_fallback']):
            p.error(f'expected verified pure HIP {stage}')
    traced = read_events(args.kernel_csv, 'Kernel_Name')
    runtime = [e for e in traced if e.name.startswith('__amd_rocclr_')]
    kernels = [e for e in traced if not e.name.startswith('__amd_rocclr_')]
    copies = read_events(args.copy_csv, 'Direction')
    gathers = [i for i, e in enumerate(kernels) if is_kernel(e, 'gather')]
    warmup, runs = cli['benchmark']['warmup'], cli['runs']
    windows = cli['chunks']
    if windows < 1 or not runs or len(gathers) != 2 * windows * (warmup + len(runs)):
        p.error('trace is not the matching fixed-audio Gufo CLI run')
    starts = gathers[::2] + [len(kernels)]
    samples = []
    for i, run in enumerate(runs, start=warmup):
        by_op = defaultdict(list)
        spans = defaultdict(float)
        steps = 0
        for j in range(i * windows, (i + 1) * windows):
            ops, times, tokens = window_ops(kernels, copies, runtime, starts[j], starts[j + 1])
            steps += tokens
            for label, event in ops:
                by_op[label].append(event.ms)
            for phase, time in times.items():
                spans[phase] += time
        samples.append((run, by_op, spans, steps))
    result = {
        'runs': len(samples), 'windows_per_run': windows, 'decoder_steps': [s[3] for s in samples],
        'host_ms': {name: stats([s[0][name] for s in samples]) for name in samples[0][0]},
        'timeline_ms': {name: stats([s[2][name] for s in samples]) for name in samples[0][2]},
        'operators': [],
    }
    for label in sorted({label for s in samples for label in s[1]}):
        measurements = [s[1].get(label, []) for s in samples]
        result['operators'].append({'operator': label, 'calls_p50': median(map(len, measurements)),
                                    'per_call_ms': stats([ms for run in measurements for ms in run]),
                                    'per_request_ms': stats(list(map(sum, measurements)))})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
