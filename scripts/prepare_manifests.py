"""Convert raw dataset folders into the common CSV manifest format.

    # ASVspoof 5 (Zenodo record 14498691): unpack any of flac_T_*.tar, flac_D_*.tar,
    # flac_E_*.tar plus ASVspoof5_protocols.tar.gz under one folder. Only utterances whose
    # audio is actually present are written, so downloading one train part = ~20% subset.
    python scripts/prepare_manifests.py asvspoof5 --root /content/data/asvspoof5 --out manifests/asvspoof5.csv

    # In-the-Wild (release_in_the_wild.zip from huggingface.co/datasets/mueller91/In-The-Wild)
    python scripts/prepare_manifests.py itw --root /content/data/release_in_the_wild --out manifests/itw.csv

    # MLAAD (+ M-AILABS bona fide)
    python scripts/prepare_manifests.py mlaad --root /data/MLAAD --real_root /data/M-AILABS \
        --train_families vits,xtts --out manifests/mlaad.csv

    # Check any manifest
    python scripts/prepare_manifests.py check manifests/asvspoof5.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsd.data import read_manifest, write_manifest  # noqa: E402

AUDIO_EXT = {".flac", ".wav", ".mp3", ".ogg"}


def _find_audio(root: Path) -> dict[str, Path]:
    """Map file stem -> path for every audio file under root."""
    return {p.stem: p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT}


# ------------------------------------------------------------------ ASVspoof 5
FILE_ID = re.compile(r"^[TDE]_\d{10}$")      # e.g. T_0000000000 (speaker IDs like T_4850 don't match)
ATTACK = re.compile(r"^A\d{2}$")             # A01..A32 attack label
CODEC = re.compile(r"^C\d{2}$")              # C01..C11 codec condition (eval/dev only)
SPLIT_OF = {"T": "train", "D": "dev", "E": "eval"}


def parse_asvspoof5_line(line: str) -> dict | None:
    """Parse one protocol row.

    ASVspoof 5 protocol columns (space separated):
      SPEAKER_ID FLAC_FILE_NAME GENDER CODEC CODEC_Q CODEC_SEED ATTACK_TAG ATTACK_LABEL KEY TMP
    e.g. 'T_4850 T_0000000000 F - - - AC3 A05 spoof -'
    Fields are located by pattern, so small format differences don't break parsing.
    """
    tok = line.split()
    fid = next((t for t in tok if FILE_ID.match(t)), None)
    key = next((t for t in tok if t in {"bonafide", "spoof"}), None)
    if not fid or not key:
        return None
    attack = next((t for t in tok if ATTACK.match(t)), "-")
    codec = next((t for t in tok if CODEC.match(t)), "-")
    return {"id": fid, "label": int(key == "bonafide"), "split": SPLIT_OF[fid[0]],
            "attack": attack if key == "spoof" else "-", "group": codec}


def asvspoof5(root: Path) -> list[dict]:
    audio = _find_audio(root)
    protos = sorted(p for p in root.rglob("ASVspoof5*.tsv"))
    if not protos:
        sys.exit(f"No ASVspoof5*.tsv protocol files under {root} — unpack ASVspoof5_protocols.tar.gz there.")
    rows, seen, missing = [], set(), 0
    for proto in protos:
        for line in proto.read_text().splitlines():
            r = parse_asvspoof5_line(line)
            if r is None or r["id"] in seen:
                continue
            seen.add(r["id"])
            if r["id"] not in audio:
                missing += 1          # part not downloaded: fine, skip it
                continue
            rows.append({"path": str(audio[r["id"]]), "label": r["label"], "dataset": "asvspoof5",
                         "split": r["split"], "attack": r["attack"], "group": r["group"]})
    print(f"ASVspoof 5: {len(rows)} utterances with audio present, {missing} listed but not downloaded.")
    return rows


# ------------------------------------------------------------------ In-the-Wild
def itw(root: Path) -> list[dict]:
    """Expects root/meta.csv with columns file, speaker, label ('bona-fide' | 'spoof'),
    and the wav files next to it. All rows go to split 'eval' (test-only set)."""
    meta = root / "meta.csv"
    if not meta.exists():
        hits = list(root.rglob("meta.csv"))
        if not hits:
            sys.exit(f"meta.csv not found under {root}")
        meta = hits[0]
    rows = []
    with open(meta, newline="") as f:
        for r in csv.DictReader(f):
            label = r["label"].strip().lower().replace("_", "-")
            rows.append({"path": str(meta.parent / r["file"]), "label": int(label == "bona-fide"),
                         "dataset": "itw", "split": "eval",
                         "attack": "-" if label == "bona-fide" else "unknown",
                         "group": r.get("speaker", "-")})
    return rows


# ------------------------------------------------------------------ MLAAD
def mlaad(root: Path, real_root: Path | None, train_families: set[str]) -> list[dict]:
    """Expects fakes at root/<...>/<language>/<model_name>/*.wav and, if given,
    M-AILABS bona fide at real_root/<language>/**/*.wav.

    Families in --train_families go to split 'train' (for RQ3 mixing);
    all others go to 'eval' (Test C, leave-family-out).
    """
    rows = []
    for p in root.rglob("*.wav"):
        model, lang = p.parent.name, p.parent.parent.name
        family = _family(model)
        split = "train" if family in train_families else "eval"
        rows.append({"path": str(p), "label": 0, "dataset": "mlaad", "split": split,
                     "attack": family, "group": lang})
    if real_root:
        langs = Counter(r["group"] for r in rows)
        for p in real_root.rglob("*.wav"):
            lang = next((part for part in p.parts if part in langs), None)
            if lang:
                rows.append({"path": str(p), "label": 1, "dataset": "mailabs", "split": "eval",
                             "attack": "-", "group": lang})
    return rows


def _family(model_name: str) -> str:
    """Heuristic architecture family from an MLAAD model folder name. Edit to taste."""
    name = model_name.lower()
    for fam in ["xtts", "yourtts", "vits", "tacotron", "glow", "fastpitch", "speecht5",
                "bark", "parler", "griffin", "mms", "overflow", "neural_hmm", "tortoise"]:
        if fam in name:
            return fam
    return name


# ------------------------------------------------------------------ checks
def check(manifest: Path):
    rows = read_manifest(manifest)
    missing = [r["path"] for r in rows if not Path(r["path"]).exists()]
    print(f"{manifest}: {len(rows)} rows, {len(missing)} missing files")
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        c = Counter(r["label"] for r in sub)
        print(f"  {split:6s} bona={c[1]:7d} spoof={c[0]:7d} attacks={len({r['attack'] for r in sub})}")
    if missing:
        print("  e.g. missing:", missing[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["asvspoof5", "itw", "mlaad", "check"])
    ap.add_argument("manifest", nargs="?", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--real_root", type=Path)
    ap.add_argument("--train_families", default="")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.dataset == "check":
        return check(a.manifest or a.out)
    if a.dataset == "asvspoof5":
        rows = asvspoof5(a.root)
    elif a.dataset == "itw":
        rows = itw(a.root)
    else:
        rows = mlaad(a.root, a.real_root, {f for f in a.train_families.split(",") if f})
    write_manifest(rows, a.out)
    print(f"Wrote {len(rows)} rows to {a.out}")
    check(a.out)


if __name__ == "__main__":
    main()
