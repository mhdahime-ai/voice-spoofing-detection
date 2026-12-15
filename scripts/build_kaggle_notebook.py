"""Generates notebooks/voice_spoofing_kaggle.ipynb — one experiment per run, no clicking needed.

On Kaggle: Settings → Accelerator: GPU T4 x2 (or P100), Internet: On.
Set EXP in the first code cell, then  Save Version → "Save & Run All (Commit)".
The run continues on Kaggle's servers after you close the laptop (up to 12 h).
"""
import json
import re
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    text = re.sub(r" \\\n\s+", " ", text.strip("\n"))
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text})


md("""
# Voice Spoofing Detection — Kaggle run (one experiment, unattended)

**How to use**
1. Right panel → **Session options**: Accelerator = **GPU T4 x2** (or P100), **Internet = On**.
2. In the next cell set `EXP` (which experiment to run).
3. Top right → **Save Version** → **Save & Run All (Commit)** → **Save**.
4. Close the laptop. Kaggle runs everything on its own (max 12 h).
5. Later: open the notebook → **Output** tab → `runs/<EXP>/results.csv`, `best.pt`, `log.csv`.

| EXP | What | Approx. time on T4 |
|---|---|---|
| `e1_lfcc_lcnn` | LFCC-LCNN baseline | 1–2 h |
| `e3_xlsr_aasist` | XLS-R + AASIST (main baseline) | 4–9 h |
| `e4_xlsr_rawboost` | + RawBoost noise | 4–9 h |
| `e5_xlsr_rawboost_codec` | + RawBoost + MP3/Opus/telephone (RQ2) | 5–10 h |

If a run hits the time limit, training pauses cleanly (`MAX_HOURS`) and the best model so far is
still evaluated. To continue it: **Add Input** → this notebook's previous version → run again
(the notebook finds `last.pt` there and resumes).
""")

code("""
EXP = 'e1_lfcc_lcnn'          # ← change this for each run
MAX_HOURS = 9.0               # training stops by then, leaving time for evaluation (Kaggle limit: 12 h)
MAX_UTTS = 8000               # clips per test set (balanced); 0 = all (slower)
A5_PARTS = ['flac_T_aa', 'flac_D_aa', 'flac_E_aa']   # add 'flac_T_ab' etc. for more training data
REPO_URL = 'https://github.com/mhdahime-ai/voice-spoofing-detection.git'

import os, glob, shutil, subprocess, time
CODE = '/kaggle/temp/voice-spoofing-detection'
DATA = '/kaggle/temp/data'
OUT  = '/kaggle/working/runs'        # everything in /kaggle/working is saved as the notebook's Output
for d in (DATA, OUT): os.makedirs(d, exist_ok=True)
T0 = time.time()
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /kaggle/temp /kaggle/working | tail -2
""")

md("## 1 · Code")
code("""
if not os.path.exists(CODE):
    !git clone -q {REPO_URL} {CODE}
%cd {CODE}
!git log --oneline | head -1
!pip install -q soundfile pyyaml
!python -m pytest -q 2>&1 | tail -1
""")

md("""
## 2 · Data

Uses datasets attached with **Add Input** if found (no download needed); otherwise downloads
In-the-Wild (Hugging Face) and the chosen ASVspoof 5 parts (Zenodo). Tars are deleted after unpacking.
""")
code("""
def find(pattern):
    hits = glob.glob(pattern, recursive=True)
    return os.path.dirname(hits[0]) if hits else None

ITW_ROOT = find('/kaggle/input/**/release_in_the_wild/meta.csv') or find('/kaggle/input/**/meta.csv')
A5_ROOT = find('/kaggle/input/**/ASVspoof5.train.tsv')
A5_ROOT = os.path.dirname(A5_ROOT) if A5_ROOT else None   # protocol may sit one level below the audio

if not ITW_ROOT:
    %cd {DATA}
    if not os.path.exists(f'{DATA}/release_in_the_wild/meta.csv'):
        !wget -q -c https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip
        !unzip -q release_in_the_wild.zip && rm release_in_the_wild.zip
    ITW_ROOT = f'{DATA}/release_in_the_wild'

if not A5_ROOT:
    ZENODO = 'https://zenodo.org/records/14498691/files'
    A5_ROOT = f'{DATA}/asvspoof5'; os.makedirs(A5_ROOT, exist_ok=True)
    %cd {A5_ROOT}
    if not os.path.exists('ASVspoof5.train.tsv'):
        !wget -q -c "{ZENODO}/ASVspoof5_protocols.tar.gz?download=1" -O ASVspoof5_protocols.tar.gz
        !tar -xzf ASVspoof5_protocols.tar.gz && rm ASVspoof5_protocols.tar.gz
    for part in A5_PARTS:
        if os.path.exists(f'.{part}.done'): continue
        !wget -q -c "{ZENODO}/{part}.tar?download=1" -O {part}.tar
        !tar -xf {part}.tar && rm {part}.tar && touch .{part}.done

%cd {CODE}
print('In-the-Wild:', ITW_ROOT, '| ASVspoof 5:', A5_ROOT)
!df -h /kaggle/temp | tail -1
print(f'elapsed {(time.time() - T0) / 60:.0f} min')
""")

md("## 3 · Manifests")
code("""
!python scripts/prepare_manifests.py asvspoof5 --root {A5_ROOT} --out manifests/asvspoof5.csv
!python scripts/prepare_manifests.py itw --root {ITW_ROOT} --out manifests/itw.csv
""")

md("## 4 · Train (resumes automatically if a previous version's `last.pt` is attached)")
code("""
prev = glob.glob(f'/kaggle/input/**/runs/{EXP}/last.pt', recursive=True)
if prev and not os.path.exists(f'{OUT}/{EXP}/last.pt'):
    shutil.copytree(os.path.dirname(prev[0]), f'{OUT}/{EXP}', dirs_exist_ok=True)
    print('Resuming from', prev[0])

budget = max(0.5, MAX_HOURS - (time.time() - T0) / 3600)
!python train.py --config configs/{EXP}.yaml --set out_dir={OUT} train.num_workers=4 train.max_hours={budget:.2f}
print(f'elapsed {(time.time() - T0) / 3600:.1f} h')
""")

md("## 5 · Phone / MP3 / Opus copies of In-the-Wild (Test E)")
code("""
!python scripts/make_coded_testsets.py --manifest manifests/itw.csv --split eval --out_dir {DATA}/coded/itw --codecs mp3_32k opus_16k tel8k --max_files 4000 --workers 4
""")

md("## 6 · Evaluate on every test set")
code("""
RUN = f'{OUT}/{EXP}'
!python evaluate.py --ckpt {RUN}/best.pt --max_utts {MAX_UTTS} --batch_size 32 --n_boot 500 \\
    --calibrate manifests/asvspoof5.csv:dev \\
    --test a5_eval=manifests/asvspoof5.csv:eval itw=manifests/itw.csv:eval \\
           itw_mp3={DATA}/coded/itw/mp3_32k/manifest.csv \\
           itw_opus={DATA}/coded/itw/opus_16k/manifest.csv \\
           itw_tel={DATA}/coded/itw/tel8k/manifest.csv
import pandas as pd
print(pd.read_csv(f'{RUN}/results.csv').to_string(index=False))
print(f'total time {(time.time() - T0) / 3600:.1f} h')
""")

md("""
## 7 · Done

Download from the **Output** tab: `runs/<EXP>/results.csv` (the numbers for your report),
`log.csv` (training curve), `best.pt` + `calibration.json` + `ood_threshold.json` (for the web app),
`breakdown_*.csv` (per attack / per codec).
""")
code("""
# Layer weights the XLS-R model learned (for a report figure); skipped for LFCC.
import torch, sys
sys.path.insert(0, CODE)
ck = torch.load(f'{OUT}/{EXP}/best.pt', map_location='cpu', weights_only=False)
w = [v for k, v in ck['model'].items() if k.endswith('layer_weights')]
if w:
    import numpy as np
    imp = torch.softmax(w[0].float(), 0).numpy()
    np.savetxt(f'{OUT}/{EXP}/layer_importance.csv', imp, delimiter=',')
    print('layer importance (0 = CNN output, 1..24 = transformer layers):', np.round(imp, 3))
!du -sh {OUT}/{EXP}
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 4}
out = Path(__file__).resolve().parents[1] / "notebooks" / "voice_spoofing_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
