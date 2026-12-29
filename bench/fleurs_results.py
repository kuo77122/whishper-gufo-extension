#!/usr/bin/env python3
"""Render a Markdown comparison from complete FLEURS campaign checkpoints."""

import argparse
import json
from pathlib import Path
import statistics

from fleurs import LOCALE_CONFIG, REVISION, load_predictions, load_split, normalize
from fleurs_all import BACKENDS

NAMES = {
    "ast_es": "Asturian", "ceb_ph": "Cebuano", "ckb_iq": "Central Kurdish", "cmn_hans_cn": "Mandarin",
    "es_419": "Latin American Spanish", "ff_sn": "Fula", "fil_ph": "Filipino", "ga_ie": "Irish",
    "ig_ng": "Igbo", "jv_id": "Javanese", "kam_ke": "Kamba", "kea_cv": "Kabuverdianu", "ky_kg": "Kyrgyz",
    "lg_ug": "Ganda", "luo_ke": "Luo", "my_mm": "Burmese", "nb_no": "Norwegian Bokmål",
    "nso_za": "Northern Sotho", "ny_mw": "Nyanja", "om_et": "Oromo", "or_in": "Odia",
    "pt_br": "Brazilian Portuguese", "umb_ao": "Umbundu", "wo_sn": "Wolof", "xh_za": "Xhosa", "zu_za": "Zulu",
}


def render(directory):
    campaign = json.loads((directory / "campaign.json").read_text(encoding="utf-8"))
    if campaign["dataset_revision"] != REVISION or campaign["clip_limit"] != 0:
        raise ValueError("expected a full campaign at the pinned FLEURS revision")
    complete = {path.parent.name for path in directory.glob("*/scores.json")}
    print("# FLEURS results\n")
    print(f"Completed: {len(complete)}/{len(LOCALE_CONFIG)} locales. Pending locales have no full-split score.\n")
    print("WER and CER are percentages; lower is better. CER retains combining marks. "
          "Agreement counts Gufo/Q8_0 transcripts that match after CER normalization. "
          "The last column shows median client wall time, not CPU time.\n")
    print("| Language | Sentences | NPU + CPU WER / CER | HIP WER / CER | Vulkan Q8_0 WER / CER | "
          "Agreement with Q8_0 (NPU / HIP) | HTTP P50 (NPU / HIP / Q8_0) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for locale, (language, whisper_name, _) in LOCALE_CONFIG.items():
        name = NAMES.get(locale) or whisper_name.capitalize()
        mode = " (auto)" if language is None else ""
        label = f"{name} (`{locale}`){mode}"
        if locale not in complete:
            print(f"| {label} | Pending | — | — | — | — | — |")
            continue
        path = directory / locale
        result = json.loads((path / "scores.json").read_text(encoding="utf-8"))
        rows = load_split(path / "test.tsv")
        if result["locale"] != locale or result["clips"] != len(rows) or result["smoke"]:
            raise ValueError(f"invalid full-split result for {locale}")
        primary = result["primary_metric"]
        review = set(result["review"] or ())
        times, predictions, cells = [], [], []
        for backend in BACKENDS:
            checkpoint = path / f"{backend}.json"
            predictions.append(load_predictions(checkpoint, rows, locale, False))
            recorded = json.loads(checkpoint.read_text(encoding="utf-8"))["records"]
            times.append(statistics.median(r["ms"] for r in recorded.values()))
            scores = result["scores_pct"][backend]
            wer, cer = (f"{scores[metric]:.2f}%" + (" ⚑" if backend in review and primary == metric else "")
                        for metric in ("wer", "cer_with_marks"))
            cells.append(f"{wer} / {cer}")
        reference = {key: normalize(text, "cer_with_marks") for key, text in predictions[-1].items()}
        matches = [sum(normalize(text, "cer_with_marks") == reference[key] for key, text in hyp.items())
                   for hyp in predictions[:2]]
        cells.extend([" / ".join(map(str, matches)), " / ".join(f"{ms:.0f} ms" for ms in times)])
        print("| " + " | ".join([label, str(len(rows)), *cells]) + " |")
    print("\n⚑: fixed-language primary error rate more than 0.5 percentage points above Q8_0. "
          "Auto-detect results are not included in that screen.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="full output directory from fleurs_all.py")
    render(parser.parse_args().campaign)


if __name__ == "__main__":
    main()
