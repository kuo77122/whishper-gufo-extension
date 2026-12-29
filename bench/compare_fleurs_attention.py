#!/usr/bin/env python3
"""Report paired FLEURS accuracy against the dataset references for two backends."""

import argparse
import json
from pathlib import Path

from fleurs import LOCALES, distance, load_predictions, load_split, normalize, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--locale', choices=LOCALES, required=True)
    parser.add_argument('--tsv', type=Path, required=True)
    parser.add_argument('--cpu', type=Path, required=True)
    parser.add_argument('--cascade', type=Path, required=True)
    parser.add_argument('--converter', nargs='+', help='stdin line converter for unified-script CER')
    args = parser.parse_args()
    _, metric = LOCALES[args.locale]
    rows = load_split(args.tsv)
    cpu = load_predictions(args.cpu, rows, args.locale, False)
    cascade = load_predictions(args.cascade, rows, args.locale, False)
    wins = losses = changes = 0
    for key, (_, raw_ref) in rows.items():
        ref = normalize(raw_ref, metric)
        base = normalize(cpu[key], metric)
        cand = normalize(cascade[key], metric)
        changes += base != cand
        if base == cand:
            continue
        delta = distance(ref, cand) - distance(ref, base)
        wins += delta < 0
        losses += delta > 0
    base, cand = (score(rows, predictions, metric) for predictions in (cpu, cascade))
    result = dict(clips=len(rows), metric=metric, cpu_pct=base, cascade_pct=cand, delta_pp=cand - base,
                  changed_normalized=changes, improved_clips=wins, regressed_clips=losses)
    if args.converter:
        base, cand = (score(rows, predictions, metric, args.converter) for predictions in (cpu, cascade))
        result['unified_script'] = dict(cpu_pct=base, cascade_pct=cand, delta_pp=cand - base)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
