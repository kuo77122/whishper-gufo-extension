#!/usr/bin/env python3
"""Count shim DMA payload requested by the pinned full-window AIR schedule."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


SEQUENCE = re.compile(r'^( +)aie\.runtime_sequence @attention_bf16\(.+\) \{$', re.M)
LOOP = re.compile(r'^ +scf\.for %\w+ = %(\w+) to %(\w+) step %(\w+) \{$', re.M)
CONSTANT = re.compile(r'%(\w+) = arith\.constant (\d+) : index')
TASK = re.compile(r'(%\w+) = aiex\.dma_configure_task_for @\w+ \{\s*'
                  r'aie\.dma_bd\(%arg([0-3]) : memref<1536x1280xbf16> offset = %\w+ len = (\d+)[^\n]*\)\s*'
                  r'aie\.end\s*\}(?: \{issue_token = true\})?\s*$', re.M)
START = re.compile(r'aiex\.dma_start_task\((%\w+)\)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mlir', type=Path, help='the build work-dir air_project/npu.air.mlir')
    args = parser.parse_args()
    text = args.mlir.read_text()
    matches = list(SEQUENCE.finditer(text))
    if len(matches) != 1:
        parser.error('expected one full-window attention_bf16 runtime sequence')
    header = matches[0]
    tail = text[header.end():]
    end = re.search(r'^' + header[1] + r'\}', tail, re.M)
    if not end:
        parser.error('unclosed runtime sequence')
    body = tail[:end.start()]
    loops = list(LOOP.finditer(body))
    constants = {name: int(value) for name, value in CONSTANT.findall(body)}
    if len(loops) != 2 or len(loops) != body.count('scf.for ') or 'repeat_count' in body:
        parser.error('expected two constant-trip nested loops and no hardware repeat count')
    ranges = [range(*(constants[name] for name in loop.groups())) for loop in loops]
    tasks = list(TASK.finditer(body))
    starts = START.findall(body)
    if (tuple(map(len, ranges)) != (10, 2) or not tasks or tasks[0].start() < loops[-1].end() or
            len(tasks) != body.count('aie.dma_bd(') or Counter(starts) != Counter(t[1] for t in tasks) or
            len(set(starts)) != len(tasks)):
        parser.error('unsupported transfer counts, task start, or loop placement')
    # In this known seq-first IR every descriptor is inside both loops.
    loop_indent = len(loops[-1][0]) - len(loops[-1][0].lstrip())
    loop_end = re.search(r'^' + ' ' * loop_indent + r'\}', body[loops[-1].end():], re.M)
    if not loop_end or tasks[-1].end() > loops[-1].end() + loop_end.start():
        parser.error('a descriptor escaped the nested loops')
    loops_per_dispatch = len(ranges[0]) * len(ranges[1])
    per_operand = Counter()
    for _, operand, elements in (t.groups() for t in tasks):
        per_operand['QKVO'[int(operand)]] += int(elements) * 2 * loops_per_dispatch
    print(json.dumps(dict(loop_trips=list(map(len, ranges)), descriptors_per_iteration=len(tasks),
                          payload_bytes=dict(sorted(per_operand.items())),
                          total_payload_bytes=per_operand.total()), indent=2))


if __name__ == '__main__':
    main()
