"""Train a spoofing countermeasure.

    python train.py --config configs/xlsr_aasist.yaml
    python train.py --config configs/lfcc_lcnn.yaml --set train.epochs=2 data.subset=0.2

Saves to <out_dir>/<run_name>/: best.pt (lowest dev EER), last.pt (for resuming), config.yaml, log.csv

Resuming: run the same command again; if last.pt exists the run continues from the
last finished epoch (set train.resume=false to start over).
train.max_hours=9 stops cleanly before a time limit (Kaggle sessions end at 12 h).
"""
from __future__ import annotations

import argparse
import os
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from vsd.augment import Augmenter
from vsd.data import SpoofDataset, balanced_sampler_weights, read_manifest, stratified_subset
from vsd.metrics import compute_eer
from vsd.models import SpoofDetector, build_model, count_parameters, load_weights, weights_to_save


def load_config(path: str, overrides: list[str]) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:  # e.g. train.epochs=2
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def score_loader(model, loader, device):
    model.eval()
    scores, labels, idxs = [], [], []
    for wav, y, i in loader:
        logits = model(wav.to(device))
        scores.append(SpoofDetector.score(logits).cpu())
        labels.append(y)
        idxs.append(i)
    return torch.cat(scores).numpy(), torch.cat(labels).numpy(), torch.cat(idxs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. train.lr=1e-4")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    tc, dc = cfg["train"], cfg["data"]
    set_seed(tc.get("seed", 1234))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_dir = Path(cfg.get("out_dir", "runs")) / cfg.get("run_name", Path(args.config).stem)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    # ------------------------------------------------------------ data
    train_rows = []
    for m in dc["train_manifests"]:
        train_rows += read_manifest(m, split="train")
    if dc.get("subset"):
        train_rows = stratified_subset(train_rows, dc["subset"], seed=tc.get("seed", 1234))
    dev_rows = read_manifest(dc["dev_manifest"], split="dev")
    if dc.get("dev_subset"):  # score only part of dev each epoch to save time
        dev_rows = stratified_subset(dev_rows, dc["dev_subset"], seed=0)

    aug_cfg = cfg.get("augment", {})
    augment = Augmenter(**aug_cfg) if aug_cfg else None
    n = cfg["model"].get("num_samples", 64_600)
    train_ds = SpoofDataset(train_rows, n, train=True, augment=augment)
    dev_ds = SpoofDataset(dev_rows, n, train=False)
    sampler = WeightedRandomSampler(balanced_sampler_weights(train_rows), len(train_rows), replacement=True)
    nw = min(tc.get("num_workers", 4), os.cpu_count() or 1)
    train_dl = DataLoader(train_ds, tc["batch_size"], sampler=sampler, num_workers=nw, drop_last=True)
    dev_dl = DataLoader(dev_ds, tc["batch_size"], shuffle=False, num_workers=nw)

    # ------------------------------------------------------------ model
    model = build_model(cfg["model"]).to(device)
    print(f"{len(train_rows)} train / {len(dev_rows)} dev utterances; "
          f"{count_parameters(model):,} trainable params; device={device}")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"] * len(train_dl))
    # Classes are balanced by the sampler; weighted CE kept configurable for experiments.
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(tc.get("class_weights", [1.0, 1.0]), device=device))
    use_amp = device == "cuda" and tc.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_eer, patience, start_epoch = float("inf"), 0, 1
    log_path, last_path = run_dir / "log.csv", run_dir / "last.pt"
    if tc.get("resume", True) and last_path.exists():
        # Continue an interrupted run (e.g. Colab disconnected) from the last finished epoch.
        st = torch.load(last_path, map_location=device, weights_only=False)
        load_weights(model, st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        best_eer, patience, start_epoch = st["best_eer"], st["patience"], st["epoch"] + 1
        print(f"Resuming from epoch {st['epoch']} (best dev EER so far {100 * best_eer:.2f}%)")
        if st.get("finished"):
            print("This run already finished. Delete last.pt to train it again.")
            return
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "dev_eer_pct", "seconds"])

    t_start, finished = time.time(), False
    for epoch in range(start_epoch, tc["epochs"] + 1):
        model.train()
        t0, total, steps = time.time(), 0.0, 0
        for wav, y, _ in train_dl:
            wav, y = wav.to(device), y.to(device)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(wav), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, tc.get("grad_clip", 5.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, steps = total + loss.item(), steps + 1
            if tc.get("max_steps_per_epoch") and steps >= tc["max_steps_per_epoch"]:
                break

        scores, labels, _ = score_loader(model, dev_dl, device)
        eer = compute_eer(scores, labels)[0]
        secs = time.time() - t0
        print(f"epoch {epoch:3d}  loss {total / max(steps, 1):.4f}  dev EER {100 * eer:.2f}%  ({secs:.0f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(total / max(steps, 1), 5), round(100 * eer, 3), round(secs)])

        if eer < best_eer:
            best_eer, patience = eer, 0
            torch.save({"model": weights_to_save(model), "config": cfg, "epoch": epoch, "dev_eer": eer},
                       run_dir / "best.pt")
        else:
            patience += 1
            if patience >= tc.get("early_stop", 5):
                print("Early stopping.")
                finished = True

        if epoch == tc["epochs"]:
            finished = True
        torch.save({"model": weights_to_save(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_eer": best_eer,
                    "patience": patience, "finished": finished}, last_path)
        if finished:
            break
        hours = (time.time() - t_start) / 3600
        if tc.get("max_hours") and hours + secs / 3600 > tc["max_hours"]:
            print(f"Pausing after {hours:.2f} h (time budget {tc['max_hours']} h). "
                  "Best model is saved; run the same command again to continue.")
            break

    print(f"Best dev EER {100 * best_eer:.2f}% -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
