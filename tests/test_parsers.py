"""Parsers for the real ASVspoof 5 and In-the-Wild layouts (built from tiny fake copies)."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_manifests import parse_asvspoof5_line  # noqa: E402


def test_asvspoof5_line_ignores_speaker_id():
    r = parse_asvspoof5_line("T_4850 T_0000000000 F - - - AC3 A05 spoof -")
    assert r == {"id": "T_0000000000", "label": 0, "split": "train", "attack": "A05", "group": "-"}
    r = parse_asvspoof5_line("E_1234 E_0000000042 M C05 - - - bonafide -")
    assert r["id"] == "E_0000000042" and r["label"] == 1 and r["split"] == "eval"
    assert r["attack"] == "-" and r["group"] == "C05"


def _wav(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, (np.random.randn(4000) * 0.1).astype(np.float32), 16000)


def test_asvspoof5_manifest_skips_parts_not_downloaded(tmp_path):
    root = tmp_path / "a5"
    _wav(root / "flac_T" / "T_0000000000.flac")
    _wav(root / "flac_T" / "T_0000000001.flac")
    (root / "ASVspoof5.train.tsv").write_text(
        "T_1 T_0000000000 F - - - AC1 A01 spoof -\n"
        "T_2 T_0000000001 M - - - - - bonafide -\n"
        "T_3 T_0000000002 M - - - AC1 A02 spoof -\n")  # audio for this one not downloaded
    out = tmp_path / "m.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/prepare_manifests.py"), "asvspoof5",
                    "--root", str(root), "--out", str(out)], check=True, capture_output=True)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 2 and {r["label"] for r in rows} == {"0", "1"}


def test_itw_manifest(tmp_path):
    root = tmp_path / "release_in_the_wild"
    _wav(root / "0.wav")
    _wav(root / "1.wav")
    (root / "meta.csv").write_text("file,speaker,label\n0.wav,Alec Guinness,spoof\n1.wav,Alec Guinness,bona-fide\n")
    out = tmp_path / "itw.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/prepare_manifests.py"), "itw",
                    "--root", str(tmp_path), "--out", str(out)], check=True, capture_output=True)
    rows = list(csv.DictReader(open(out)))
    assert [r["label"] for r in rows] == ["0", "1"] and rows[0]["split"] == "eval"
