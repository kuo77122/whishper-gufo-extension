#!/usr/bin/env python3
"""Freeze matching full-window NPU/HIP Gufo CLI measurements and raw outputs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess


NPU_ENCODER = 'gufo-bfpgemm+cascade-attention'
NPU_DECODER = 'gufo-bfpgemm-prefill+cpu-vnni-decode'
HIP_ENCODER = 'hip-bf16-gemm+flash64'
HIP_DECODER = 'hip-bf16-prefill+w8a32-decode'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def check(payload, backend, decoder, repeats):
    for stage, expected in [('audio_encoder', backend), ('text_decoder', decoder)]:
        info = payload['inference_provenance'][stage]
        if info['backend'] != expected or not info['execution_verified'] or info['cpu_fallback']:
            raise ValueError(f'wrong {stage} provenance: {info}')
    if payload['audio_tokens'] != 1500 * payload['chunks']:
        raise ValueError('the execution did not use only full 1,500-row windows')
    if len(payload['runs']) != repeats or any(r.get('load_ms', 0) != 0 for r in payload['runs']):
        raise ValueError('expected measured samples with load excluded')
    if not payload['text'].strip():
        raise ValueError('empty transcript')


def summary(runs):
    result = {}
    for key in ('total_ms', 'audio_encoder_ms', 'text_decoder_ms', 'feature_extraction_ms', 'decode_audio_ms'):
        values = sorted(r[key] for r in runs)
        result[key] = dict(p50=statistics.median(values), p95=values[math.ceil(len(values) * .95) - 1],
                           sd=statistics.pstdev(values))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ('npu-gufo', 'hip-gufo', 'portable', 'hip-sdk', 'model', 'cascade', 'out'):
        p.add_argument('--' + option, type=Path, required=True)
    p.add_argument('--language', default='en', help="language code, or 'auto' to detect it")
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeat', type=int, default=20)
    p.add_argument('--blocks', type=int, default=2, help='reverse backend order every block')
    p.add_argument('audio', type=Path, nargs='+')
    a = p.parse_args()
    if a.warmup < 1 or a.repeat < 2 or a.blocks < 1:
        p.error('require at least one warmup, two samples, and one block')
    a.out.mkdir(parents=True)
    env_hip = os.environ.copy()
    env_hip['LD_LIBRARY_PATH'] = str(a.hip_sdk.resolve() / 'lib') + (
        ':' + env_hip['LD_LIBRARY_PATH'] if env_hip.get('LD_LIBRARY_PATH') else '')
    runner = Path(__file__).with_name('run_encoder_block.sh').resolve()
    common = ['--model', str(a.model.resolve()), '--format', 'json', '--whisper-timestamps',
              '--warmup', str(a.warmup), '--repeat', str(a.repeat)]
    if a.language != 'auto':
        common.extend(['--language', a.language])
    setups = {
        'npu': (['sh', str(runner), str(a.portable), str(a.npu_gufo), 'transcribe'],
                ['--whisper-cpu-decoder', '--whisper-encoder-attention', 'cascade',
                 '--whisper-npu-designs', str(a.cascade)], os.environ, NPU_ENCODER, NPU_DECODER),
        'hip': ([str(a.hip_gufo.resolve()), 'transcribe'], ['--whisper-hip'], env_hip, HIP_ENCODER, HIP_DECODER),
    }
    report = dict(files={}, measured_per_block=a.repeat, warmup=a.warmup, blocks=a.blocks, language=a.language,
                  timestamps=True, hashes={str(f): digest(f) for f in [a.npu_gufo, a.hip_gufo,
                    a.cascade / 'cascade.xclbin', a.cascade / 'cascade.insts', a.model / 'model.safetensors']})
    for i, audio in enumerate(a.audio):
        record = dict(sha256=digest(audio), blocks=[])
        report['files'][str(audio)] = record
        first = {}
        for block in range(a.blocks):
            order = list(setups)
            if block % 2:
                order.reverse()
            measured = {}
            for backend in order:
                prefix, flags, env, encoder, decoder = setups[backend]
                command = [*prefix, str(audio.resolve()), *common, *flags]
                target = a.out / f'{i}-{block}-{backend}'
                with target.with_suffix('.json').open('w') as stdout, target.with_suffix('.log').open('w') as stderr:
                    subprocess.run(command, stdout=stdout, stderr=stderr, env=env, check=True, timeout=90)
                payload = json.loads(target.with_suffix('.json').read_text())
                check(payload, encoder, decoder, a.repeat)
                transcript = (payload['text'], payload.get('segments'))
                if first.setdefault(backend, transcript) != transcript:
                    raise ValueError(f'{audio} differs across blocks on {backend}')
                measured[backend] = dict(command=command, file=target.name + '.json', chunks=payload['chunks'],
                                         tokens=payload['generated_tokens'], timings=summary(payload['runs']))
                print(audio.name, block, backend, measured[backend]['timings']['total_ms'], flush=True)
            record['blocks'].append(measured)
        record['backend_text_equal'] = first['npu'][0] == first['hip'][0]
        record['backend_segments_equal'] = first['npu'][1] == first['hip'][1]
    (a.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
