#!/usr/bin/env python3
"""Validate a captured packet stream and summarize the pinned MLIR-AIE decode."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from aie.utils.trace.parse import parse_mlir_trace_events, parse_trace
from aie.utils.trace.utils import parse_pkt_hdr_in_stream


def decode(raw, mlir, waveform):
    words = np.fromfile(raw, dtype="<u4")
    if not words.size or words.size % 8 or not words[0] or words[-1]:
        raise ValueError("expected a nonempty stream with unused zero-filled trace capacity")
    # Fixed packet size including one header; zero payload words are legitimate.
    last_nonzero = words.size - 1 - int(np.argmax(words[::-1] != 0))
    extent = (last_nonzero // 8 + 1) * 8
    packets = Counter()
    for offset in range(0, extent, 8):
        header = parse_pkt_hdr_in_stream(words[offset])
        if not header["valid"]:
            raise ValueError(f"invalid trace packet header at byte {offset * 4}")
        packets[header["type"], header["row"], header["col"], header["id"]] += 1
    locations, _, _ = parse_mlir_trace_events(mlir, colshift=0)
    expected = {(kind, *map(int, loc.split(",")))
                for kind, tiles in enumerate(locations) for loc in tiles}
    if {key[:3] for key in packets} != expected or len(packets) != len(expected):
        raise ValueError(f"packet sources do not match lowered configuration: {packets=}, {expected=}")
    events = parse_trace(words[:extent], mlir, colshift=0)
    names = {e["pid"]: e["args"]["name"] for e in events if e["name"] == "process_name"}
    configured = defaultdict(list)
    counts = defaultdict(Counter)
    first = {}
    last = {}
    for event in events:
        pid, name, phase = event["pid"], event["name"], event["ph"]
        if name == "thread_name":
            configured[pid].append(event["args"]["name"])
        if phase == "M":
            continue
        cycle = event["ts"]
        if cycle < last.get(pid, 0):
            raise ValueError(f"time moved backward on {names[pid]}")
        first.setdefault(pid, cycle)
        last[pid] = cycle
        counts[pid][(name, phase)] += 1
    if set(counts) != set(names):
        raise ValueError("one or more configured streams decoded to metadata only")
    if waveform:
        with gzip.open(waveform, "wt") as out:
            json.dump(events, out, separators=(",", ":"))
    return {
        "trace_bytes": extent * 4,
        "packets": [dict(type=k[0], row=k[1], column=k[2], id=k[3], count=v)
                    for k, v in sorted(packets.items())],
        "tiles": {name: {"configured": configured[pid],
                         "first_decoded_cycle": first[pid], "last_decoded_cycle": last[pid],
                         "trace_view_transitions": {f"{n}/{p}": c for (n, p), c in sorted(counts[pid].items())}}
                  for pid, name in names.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("lowered_trace_mlir", type=Path)
    parser.add_argument("--waveform-gzip", type=Path)
    args = parser.parse_args()
    summary = decode(args.capture, args.lowered_trace_mlir.read_text(), args.waveform_gzip)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
