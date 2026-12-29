#!/usr/bin/env python3
"""Record warm Whisper HTTP requests with fixed language and native timestamps."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess

from xdna2_baseline import HIP_DECODER, HIP_ENCODER, NPU_DECODER, NPU_ENCODER


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('backend', choices=('npu', 'hip', 'fastflowlm', 'vulkan'))
    p.add_argument('url')
    p.add_argument('audio', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeat', type=int, default=20)
    a = p.parse_args()
    if a.warmup < 1 or a.repeat < 2:
        p.error('require a warmup and at least two measured requests')
    target = 'whisper-v3:turbo' if a.backend == 'fastflowlm' else 'whisper-large-v3-turbo'
    command = ['curl', '-fsS', '--max-time', '20', '-w', '\n%{time_total}', a.url,
               '-F', f'model={target}', '-F', 'language=en', '-F', 'response_format=verbose_json',
               '-F', 'temperature=0', '-F', f'file=@{a.audio}']
    if a.backend == 'vulkan':
        command += ['-F', 'temperature_inc=0']
    first = None
    elapsed = []
    with a.out.open('x') as out:
        for i in range(-a.warmup, a.repeat):
            raw = subprocess.check_output(command)
            body, duration = raw.rsplit(b'\n', 1)
            result = json.loads(body)
            if not result['text'].strip() or not result.get('segments') or result.get('incomplete'):
                raise ValueError('expected a completed timed transcript')
            if a.backend in ('npu', 'hip'):
                encoder, decoder = (NPU_ENCODER, NPU_DECODER) if a.backend == 'npu' else (HIP_ENCODER, HIP_DECODER)
                for stage, name in [('audio_encoder', encoder), ('text_decoder', decoder)]:
                    proof = result['inference_provenance'][stage]
                    if proof['backend'] != name or not proof['execution_verified'] or proof['cpu_fallback']:
                        raise ValueError(f'unexpected {stage}: {proof}')
            transcript = (result['text'], [(s['start'], s['end'], s['text']) for s in result['segments']])
            if first is None:
                first = transcript
            elif transcript != first:
                raise ValueError('transcript or timestamps changed across repeats')
            ms = 1000 * float(duration)
            if i >= 0:
                elapsed.append(ms)
            print(json.dumps(dict(backend=a.backend, i=i, ms=ms, result=result), ensure_ascii=False), file=out)
            out.flush()
    elapsed.sort()
    print(json.dumps(dict(backend=a.backend, p50=statistics.median(elapsed),
                          p95=elapsed[(95 * len(elapsed) + 99) // 100 - 1], sd=statistics.pstdev(elapsed))))


if __name__ == '__main__':
    main()
