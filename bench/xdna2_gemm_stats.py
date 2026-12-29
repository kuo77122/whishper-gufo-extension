#!/usr/bin/env python3
"""Summarize paired xdna2_gemm_roofline profile and unprofiled wall logs."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import pstdev


def fields(line):
    return dict(token.split("=", 1) for token in line.split()[1:])


def load(path):
    accuracy, samples = {}, defaultdict(list)
    sample = None
    with path.open() as log:
        for line in log:
            if line.startswith("accuracy "):
                _, name, values = line.split(maxsplit=2)
                accuracy[name] = fields("accuracy " + values)
            elif line.startswith("sample "):
                if sample is not None:
                    raise ValueError(f"{path}: unterminated sample {sample}")
                _, name, mode, run = line.split()
                sample, dispatches = (name, mode, int(run)), []
            elif line.startswith("roof_dispatch ") and sample is not None:
                dispatches.append(fields(line))
            elif line.startswith("sample_end "):
                if sample is None:
                    raise ValueError(f"{path}: sample_end without a sample")
                name, mode, run = sample
                if run >= 0:
                    samples[name, mode].append((run, float(fields(line)["wall_us"]), dispatches))
                sample = None
    if sample is not None or not samples:
        raise ValueError(f"{path}: incomplete benchmark log")
    return accuracy, samples


def describe(values):
    values = sorted(values)
    return tuple(values[math.ceil(f * len(values)) - 1] for f in (0.5, 0.95)) + (pstdev(values),)


def show(key, values):
    p50, p95, stddev = describe(values)
    print(f"  {key:30s} {p50:10.3f} {p95:10.3f} {stddev:10.3f}")


def geometry(dispatches):
    return tuple(tuple(int(d[k]) for k in
                       ("jobs", "band", "kp", "groups", "nominal_ops", "executed_ops"))
                 for d in dispatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("wall", type=Path)
    args = parser.parse_args()
    acc, profile = load(args.profile)
    wall_acc, wall = load(args.wall)
    if profile.keys() != wall.keys() or acc != wall_acc:
        raise ValueError("profile and wall cases or accuracy do not agree")
    print("metric                               p50        p95     stddev")
    for (name, mode), records in profile.items():
        wall_records = wall[name, mode]
        expected_runs = list(range(len(records)))
        if ([r for r, _, _ in records] != expected_runs or
                [r for r, _, _ in wall_records] != expected_runs or
                any(ds for _, _, ds in wall_records)):
            raise ValueError(f"{name} {mode}: missing, duplicate, or incorrectly profiled samples")
        geometries = {geometry(ds) for _, _, ds in records}
        if len(geometries) != 1 or () in geometries:
            raise ValueError(f"{name} {mode}: missing or inconsistent dispatch plans")
        dispatches = geometries.pop()
        logical = math.prod(int(acc[name][dim]) for dim in "MNK") * 2
        nominal, executed = (sum(d[i] for d in dispatches) for i in (4, 5))
        print(f"{name} {mode} repeats={len(records)} {acc[name]}")
        print(f"  dispatch jobs/band/Kp/N_groups/nominal_ops/executed_ops={dispatches} "
              f"logical_ops={logical} nominal/logical={nominal/logical:.6f} "
              f"executed/logical={executed/logical:.6f}")
        show("unprofiled_wall_us", [t for _, t, _ in wall_records])
        show("profiled_wall_us", [t for _, t, _ in records])
        totals = {k: [sum(float(d[k]) for d in ds) for _, _, ds in records]
                  for k in ("pack_us", "a_sync_us", "a_sync_bytes", "stream_us", "submit_us", "wait_us",
                            "start_wait_us", "unpack_us", "c_sync_thread_us", "c_sync_bytes")}
        totals["pack_minus_sync_stream_us"] = [p - a - s for p, a, s in
                                                zip(totals["pack_us"], totals["a_sync_us"], totals["stream_us"])]
        for key, values in totals.items():
            show(key, values)
        for label, ops in (("logical", logical), ("padded", executed), ("nominal_rect", nominal)):
            show(f"{label}_wall_TOPS", [ops / t / 1e6 for _, t, _ in wall_records])
            show(f"{label}_start_wait_TOPS", [ops / t / 1e6 for t in totals["start_wait_us"]])


if __name__ == "__main__":
    main()
