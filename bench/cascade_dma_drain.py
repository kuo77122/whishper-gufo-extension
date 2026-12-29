#!/usr/bin/env python3
"""Experimental completion fence for the single-block AIR cascade feed schedule."""

import argparse
from collections import defaultdict, deque
from pathlib import Path
import re


ALLOC = re.compile(r'aie\.shim_dma_allocation @(\w+)\((%\w+), (MM2S|S2MM), (\d+)\)')
CONFIG = re.compile(r'\s*(%\w+) = aiex\.dma_configure_task_for @(\w+) \{')
ACTION = re.compile(r'^(\s*)aiex\.dma_(start|await|free)_task\((%\w+)\)\s*$')


def drain(source):
    if source.count('aie.runtime_sequence @attention_bf16(') != 1:
        raise ValueError('expected one seq-first attention runtime sequence')
    start = source.index('aie.runtime_sequence @attention_bf16(')
    prefix, schedule = source[:start], source[start:]
    allocs = {name: (tile, direction, channel) for name, tile, direction, channel in ALLOC.findall(prefix)}
    tasks, configured, started, completed, freed = {}, set(), set(), set(), set()
    queues = defaultdict(deque)
    result = []
    configuring = None
    blocks = 0
    for line in schedule.splitlines(keepends=True):
        if match := CONFIG.fullmatch(line.rstrip()):
            task, name = match.groups()
            if configuring or name not in allocs or task in tasks:
                raise ValueError(f'unexpected DMA task: {line.strip()}')
            configuring = task
            tasks[task] = allocs[name]
            blocks = 0
        elif configuring:
            blocks += 'aie.dma_bd(' in line
            if line.strip().startswith('}'):
                if blocks != 1 or line.strip() not in ('}', '} {issue_token = true}'):
                    raise ValueError(f'expected one non-repeating BD for {configuring}')
                line = line[:line.index('}')] + '} {issue_token = true}\n'
                configured.add(configuring)
                configuring = None
        elif match := ACTION.fullmatch(line.rstrip()):
            indent, action, task = match.groups()
            if task not in configured or task in freed:
                raise ValueError(f'invalid DMA lifecycle: {line.strip()}')
            queue = queues[tasks[task]]
            if action == 'start':
                if task in started:
                    raise ValueError(f'repeated start for {task}')
                started.add(task)
                queue.append(task)
            else:
                if task not in started:
                    raise ValueError(f'wait or free before start for {task}')
                # Shim completion tokens retire in channel order, not by SSA ID.
                while task not in completed:
                    oldest = queue.popleft()
                    result.append(f'{indent}aiex.dma_await_task({oldest})\n')
                    completed.add(oldest)
                if action == 'await':
                    continue
                freed.add(task)
        elif 'aiex.dma_' in line:
            raise ValueError(f'unsupported DMA operation: {line.strip()}')
        result.append(line)
    if not tasks or not (set(tasks) == started == completed == freed) or any(queues.values()):
        raise ValueError('not all DMA tasks are started, completed and freed')
    return prefix + ''.join(result), len(tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result, tasks = drain(args.source.read_text())
    args.output.write_text(result)
    print(f'explicit completion for {tasks} shim DMA tasks per loop body')


if __name__ == '__main__':
    main()
