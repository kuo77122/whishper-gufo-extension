#!/usr/bin/env python3
"""Compare fixed and optional short cascade HTTP paths, alone or with Vulkan LLM load."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from time import perf_counter
import wave

from compare_npu_attention import request
from llm_contention import generate


def short_expected(audio):
    with wave.open(str(audio), 'rb') as wav:
        if wav.getframerate() != 16000:
            raise ValueError(f'{audio}: use a 16 kHz WAV for window-selection measurements')
        return wav.getnframes() // 160 <= 1500


def sample(pool, llm, url, backend, audio, phase):
    if phase == 'alone':
        elapsed, result = request(url, backend, audio)
        return dict(asr_ms=elapsed, text=result['text'], segments=result['segments'])
    submitted, first = Event(), Event()
    llm_run = pool.submit(generate, llm, submitted, first)
    row = {}
    if url:
        if not (first if phase == 'decode' else submitted).wait(15):
            if llm_run.done():
                llm_run.result()
            raise TimeoutError(f'LLM did not enter {phase}')
        start = perf_counter()
        elapsed, result = request(url, backend, audio)
        end = perf_counter()
        row.update(asr_ms=elapsed, text=result['text'], segments=result['segments'])
    llm_times = llm_run.result()
    llm_end = llm_times.pop('llm_end')
    row.update(llm_times)
    if url:
        row['overlap_ms'] = (min(end, llm_end) - start) * 1000
        if row['overlap_ms'] <= 0:
            raise ValueError(f'ASR did not overlap the LLM request in {phase}')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed', help='Gufo /v1/audio/transcriptions with a 30 s cascade')
    parser.add_argument('--short', help='Gufo /v1/audio/transcriptions with the short option')
    parser.add_argument('--llm', help='optional Vulkan llama-server /completion URL')
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('audio', type=Path, nargs='+')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds must be positive')
    if not (args.fixed or args.short):
        parser.error('use --fixed, --short, or both; a single server avoids sharing NPU contexts')
    with args.out.open('x', encoding='utf-8') as out, ThreadPoolExecutor(1) as pool:
        for audio in args.audio:
            endpoints = []
            if args.fixed:
                endpoints.append(('fixed', args.fixed, 'cascade'))
            if args.short:
                endpoints.append(('short', args.short, 'cascade-750' if short_expected(audio) else 'cascade'))
            for phase in ('alone', 'prefill', 'decode') if args.llm else ('alone',):
                modes = endpoints if phase == 'alone' else [("none", None, None), *endpoints]
                for trial in range(args.rounds + 1):
                    shift = trial % len(modes)
                    for mode, url, backend in modes[shift:] + modes[:shift]:
                        row = sample(pool, args.llm, url, backend, audio, phase)
                        row.update(audio=str(audio), phase=phase, trial=trial, mode=mode, backend=backend)
                        out.write(json.dumps(row, ensure_ascii=False) + '\n')
                        out.flush()
                        print(audio.stem, phase, trial, mode, flush=True)


if __name__ == '__main__':
    main()
