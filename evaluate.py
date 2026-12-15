"""Score test sets with a trained checkpoint and write a results table.

    python evaluate.py --ckpt runs/xlsr_aasist/best.pt \
        --test asvspoof5_eval=manifests/asvspoof5.csv:eval \
               itw=manifests/itw.csv:eval \
               mlaad=manifests/mlaad.csv:eval \
        --calibrate manifests/asvspoof5.csv:dev \
        --breakdown attack group

Outputs in the checkpoint's folder:
    scores_<name>.csv           per-utterance scores (+ calibrated LLR, energy)
    results.csv                 one row per test set (EER, CI, minDCF, actDCF, Cllr)
    breakdown_<name>_<col>.csv  EER per attack / codec / language / TTS family
"""
from __future__ import annotations

import argparse
import os
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vsd.calibration import LogisticCalibrator, energy_score, ood_threshold
from vsd.data import SpoofDataset, read_manifest
from vsd.metrics import compute_eer, full_report
from vsd.models import SpoofDetector, build_model, load_weights


@torch.no_grad()
def run(model, rows, device, batch_size, num_samples):
    dl = DataLoader(SpoofDataset(rows, num_samples, train=False), batch_size, shuffle=False, num_workers=min(4, os.cpu_count() or 1))
    model.eval()
    s, e = [], []
    for wav, _, _ in dl:
        logits = model(wav.to(device))
        s.append(SpoofDetector.score(logits).cpu())
        e.append(energy_score(logits).cpu())
    return torch.cat(s).numpy(), torch.cat(e).numpy()


def sample_rows(rows, max_utts: int, seed: int = 0):
    """Balanced random sample (half bona fide, half spoof) when a set is larger than max_utts."""
    if not max_utts or len(rows) <= max_utts:
        return rows
    import random
    rng = random.Random(seed)
    bona = [r for r in rows if r["label"] == 1]
    spoof = [r for r in rows if r["label"] == 0]
    half = max_utts // 2
    return rng.sample(bona, min(half, len(bona))) + rng.sample(spoof, min(half, len(spoof)))


def parse_spec(spec: str):
    path, _, split = spec.partition(":")
    return path, (split or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", nargs="+", required=True, help="name=manifest.csv[:split]")
    ap.add_argument("--calibrate", help="manifest.csv[:split] used to fit calibration (dev only!)")
    ap.add_argument("--breakdown", nargs="*", default=["attack", "group"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--max_utts", type=int, default=0,
                    help="0 = all; else score a balanced random sample of this many per set (saves time)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"]).to(device)
    load_weights(model, ck["model"])
    n = cfg["model"].get("num_samples", 64_600)
    out_dir = Path(args.ckpt).parent

    calib, ood_thr = None, None
    if args.calibrate:
        rows = sample_rows(read_manifest(*parse_spec(args.calibrate)), args.max_utts)
        s, e = run(model, rows, device, args.batch_size, n)
        calib = LogisticCalibrator().fit(s, [r["label"] for r in rows])
        calib.save(out_dir / "calibration.json")
        ood_thr = ood_threshold(e, coverage=0.95)
        (out_dir / "ood_threshold.json").write_text(json.dumps({"threshold": ood_thr, "coverage": 0.95}))
        print(f"Calibration a={calib.a:.3f} b={calib.b:.3f}; OOD energy threshold={ood_thr:.3f}")

    results = []
    for spec in args.test:
        name, _, rest = spec.partition("=")
        rows = sample_rows(read_manifest(*parse_spec(rest)), args.max_utts)
        labels = np.array([r["label"] for r in rows])
        s, e = run(model, rows, device, args.batch_size, n)
        llr = calib.transform(s) if calib else s

        with open(out_dir / f"scores_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "attack", "group", "score", "llr", "energy", "trusted"])
            for r, si, li, ei in zip(rows, s, llr, e):
                trusted = "" if ood_thr is None else int(ei >= ood_thr)
                w.writerow([r["path"], r["label"], r["attack"], r["group"],
                            f"{si:.5f}", f"{li:.5f}", f"{ei:.5f}", trusted])

        rep = full_report(llr, labels, n_boot=args.n_boot).as_row()
        if ood_thr is not None:
            rep["flagged_untrusted_%"] = round(100 * float(np.mean(e < ood_thr)), 2)
        results.append({"test_set": name, **rep})
        print(name, rep)

        for col in args.breakdown:
            by = defaultdict(list)
            for r, si in zip(rows, s):
                by[r.get(col, "-")].append((si, r["label"]))
            bona = [x for x in zip(s, labels) if x[1] == 1]
            out = []
            for key, items in sorted(by.items()):
                spoof_here = [x for x in items if x[1] == 0]
                bona_here = [x for x in items if x[1] == 1]
                # Per-attack EER: that attack's spoofs vs ALL bona fide (ASVspoof practice);
                # per-group (codec/language): that group's bona fide vs that group's spoofs.
                pool = spoof_here + (bona if col == "attack" else bona_here)
                if spoof_here and any(lbl == 1 for _, lbl in pool):
                    ss, ll = zip(*pool)
                    out.append({col: key, "n_spoof": len(spoof_here),
                                "EER_%": round(100 * compute_eer(np.array(ss), np.array(ll))[0], 3)})
            if out:
                with open(out_dir / f"breakdown_{name}_{col}.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(out[0]))
                    w.writeheader()
                    w.writerows(out)

    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list({k: None for r in results for k in r}))
        w.writeheader()
        w.writerows(results)
    print(f"Wrote {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
