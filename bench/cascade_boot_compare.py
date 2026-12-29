#!/usr/bin/env python3
"""Compare compiler-emitted AIE2P boot writes with a cascade switch (static only)."""

import argparse
from collections import Counter
from pathlib import Path
import struct


FULL = 0xFFFFFFFF


def words(path):
    return tuple(value for (value,) in struct.iter_unpack('<I', path.read_bytes()))


def merge(state, address, mask, value):
    known, previous = state.get(address, (0, 0))
    state[address] = known | mask, (previous & ~mask) | (value & mask)


def boot(directory):
    state = {}
    # The compiler's BIF applies these three CDOs in this order.
    for phase in ('elfs', 'init', 'enable'):
        path, = directory.glob(f'*_aie_cdo_{phase}.bin')
        stream = words(path)
        if stream[:3] != (4, 0x4F4443, 0x200) or stream[3] != len(stream) - 5:
            raise ValueError(f'{path}: expected CDO v2 with matching length')
        i = 5
        while i < len(stream):
            header = stream[i]
            i += 1
            count, opcode = header >> 16, header & 0xFFFF
            if count == 0xFF:
                count = stream[i]
                i += 1
            args = stream[i:i + count]
            i += count
            if len(args) != count:
                raise ValueError(f'{path}: truncated CDO command')
            if opcode == 0x111:  # nop, including padding
                continue
            if len(args) < 3 or args[0] != 0:
                raise ValueError(f'{path}: unsupported address or command {opcode:#x}')
            address = args[1]
            if opcode == 0x105:  # DMA write block
                for offset, value in enumerate(args[2:]):
                    merge(state, address + 4 * offset, FULL, value)
            elif opcode == 0x107 and count == 4:
                merge(state, address, args[2], args[3])
            elif opcode == 0x108 and count == 3:
                merge(state, address, FULL, args[2])
            else:
                raise ValueError(f'{path}: unsupported CDO command {opcode:#x}')
    return state


def apply_txn(state, path):
    stream = words(path)
    if stream[0] != 0x06040100 or stream[1] != 0x108 or stream[3] != 4 * len(stream):
        raise ValueError(f'{path}: expected AIE2P 8-column TXN v0.1')
    i = 4
    first_start = None
    for _ in range(stream[2]):
        opcode, address = stream[i], stream[i + 2]
        if opcode == 0 and stream[i + 5] == 24:
            merge(state, address, FULL, stream[i + 4])
            i += 6
        elif opcode == 3 and stream[i + 6] == 28:
            if first_start is None and address & 0xFFFFF == 0x32000 and stream[i + 4:i + 6] == (0, 2):
                first_start = i
            merge(state, address, stream[i + 5], stream[i + 4])
            i += 7
        elif opcode == 1 and stream[i + 3] >= 16 and stream[i + 3] % 4 == 0:
            end = i + stream[i + 3] // 4
            for offset, value in enumerate(stream[i + 4:end]):
                merge(state, address + 4 * offset, FULL, value)
            i = end
        else:
            raise ValueError(f'{path}: unsupported TXN command {opcode:#x}')
    if i != len(stream):
        raise ValueError(f'{path}: TXN length does not match its commands')
    return stream, first_start


def compare(label, target, observed, verbose):
    mismatches = Counter()
    for address, (target_mask, target_value) in sorted(target.items()):
        mask, value = observed.get(address, (0, 0))
        unknown = target_mask & ~mask
        difference = target_mask & mask & (target_value ^ value)
        if not (unknown or difference):
            continue
        col, row, offset = address >> 25, (address >> 20) & 31, address & 0xFFFFF
        kind = 'shim' if row == 0 else 'mem' if row == 1 else 'core'
        mismatches[kind, offset & ~0xFFF, 'different' if difference else 'unknown'] += 1
        if verbose:
            print(f'{label}: ({col},{row}) {offset:#07x} target={target_value:#010x} '
                  f'observed={value:#010x} unknown={unknown:#010x} different={difference:#010x}')
    for (kind, page, status), count in sorted(mismatches.items()):
        print(f'{label}: {kind:4} {page:#07x} {status}: {count} words')
    print(f'{label}: {mismatches.total()} / {len(target)} cascade CDO words not matched')


def replay_omitted_locks(target, initial, path, output):
    after = initial.copy()
    stream, first_start = apply_txn(after, path)
    # Keep the experiment limited to the 24 CDO-observed lock #4 values.
    candidates = {(col << 25) | (row << 20) | 0x1F040 for col in range(8) for row in (3, 4, 5)}
    delta = {
        address for address, (mask, value) in target.items()
        if address not in after or mask & (~after[address][0] | (value ^ after[address][1]))
    }
    if first_start is None or delta != candidates or any(
        target[address] != (FULL, 0) or after[address] != (FULL, 2) for address in delta
    ):
        raise ValueError('expected only the 24 omitted lock clears before the first core start')
    # Insert compiler-emitted zero values while the cores are held in reset.
    ops = tuple(word for address in sorted(delta) for word in (0, 0, address, 0, 0, 24))
    header = (*stream[:2], stream[2] + len(delta), stream[3] + 4 * len(ops))
    result = (*header, *stream[4:first_start], *ops, *stream[first_start:])
    with output.open('xb') as file:
        file.write(struct.pack(f'<{len(result)}I', *result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bfp_cdo', type=Path)
    parser.add_argument('cascade_cdo', type=Path)
    parser.add_argument('to_attention', type=Path)
    parser.add_argument('--detail', action='store_true')
    parser.add_argument('--lock-replay-output', type=Path, metavar='NEW_TXN',
                        help='insert the observed 24 lock clears for the diagnostic run')
    args = parser.parse_args()
    target = boot(args.cascade_cdo)
    bfp = boot(args.bfp_cdo)
    for label, initial in [('native', target.copy()), ('bfp', bfp.copy())]:
        apply_txn(initial, args.to_attention)
        compare(label, target, initial, args.detail)
    if args.lock_replay_output:
        replay_omitted_locks(target, bfp, args.to_attention, args.lock_replay_output)


if __name__ == '__main__':
    main()
