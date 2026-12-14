"""Generates notebooks/voice_spoofing_colab.ipynb (run once; the .ipynb is committed)."""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    import re
    text = re.sub(r" \\\n\s+", " ", text.strip("\n"))   # one line per shell command (IPython-safe)
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text})


md("""
# Voice Spoofing Detection — Colab workflow

MSc AI placement project, University of East London · Mit Dahime

Run the cells **from top to bottom**. Each step says what it does and roughly how long it takes.

| Step | What | Time (approx.) |
|---|---|---|
| 0 | Check GPU, connect Google Drive | 1 min |
| 1 | Get the code | 1 min |
| 2 | Download data (In-the-Wild + part of ASVspoof 5) | 20–40 min, **every new session** |
| 3 | Build manifests (lists of audio files + labels) | 2 min |
| 4 | Quick check: unit tests | 1 min |
| 5 | **E1** — LFCC-LCNN baseline | 1–2 h |
| 6 | Make phone / MP3 test copies (Test E) | 15–30 min |
| 7 | Evaluate E1 on all test sets | 15–30 min |
| 8 | **E3–E5** — XLS-R models (same pattern) | 3–6 h each |
| 9 | Try the web app | 2 min |

**Before you start:** `Runtime → Change runtime type → T4 GPU`.

**Important about Colab:** the session's local disk is wiped when it disconnects. Code and data are
re-created each session (steps 1–3); **trained models and results are saved to Google Drive**, so they are never lost.
""")

md("## 0 · Check GPU and connect Google Drive")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')

WORK = '/content/drive/MyDrive/voice-spoofing'   # results + checkpoints live here (kept between sessions)
DATA = '/content/data'                            # audio lives here (fast local disk, wiped each session)
import os, pandas as pd; os.makedirs(WORK, exist_ok=True); os.makedirs(DATA, exist_ok=True)
print('Results folder:', WORK)
""")

md("""
## 1 · Get the code

Option A (recommended): the code is on GitHub. Change `REPO_URL` if your repository name is different.
If the repository is **private**, use a GitHub personal access token in the URL, or use option B.

Option B: upload `voice-spoofing-detection.zip` to `MyDrive/voice-spoofing/` and set `USE_ZIP = True`.
""")
code("""
REPO_URL = 'https://github.com/mhdahime-ai/voice-spoofing-detection.git'
USE_ZIP = False

%cd /content
if USE_ZIP:
    !unzip -qo {WORK}/voice-spoofing-detection.zip -d /content
elif not os.path.exists('/content/voice-spoofing-detection'):
    !git clone -q {REPO_URL}
else:
    !git -C /content/voice-spoofing-detection pull -q
%cd /content/voice-spoofing-detection
!pip install -q soundfile pyyaml gradio
!ffmpeg -version | head -1
""")

md("""
## 2 · Download data

**In-the-Wild** (real-world deepfakes, test only): one zip from Hugging Face.

**ASVspoof 5** (Zenodo record 14498691, 142 GB in total) is split into parts. We download only:

| Part | What | Size |
|---|---|---|
| `ASVspoof5_protocols.tar.gz` | labels for every file | 20 MB |
| `flac_T_aa.tar` | 1 of 5 training parts (≈ 20% of training data) | 6.6 GB |
| `flac_D_aa.tar` | 1 of 3 development parts | several GB |
| `flac_E_aa.tar` | 1 of 10 evaluation parts | several GB |

To train on **more data** later, add `flac_T_ab` (and so on) to `A5_PARTS` and re-run steps 2–3.
Each tar is deleted after unpacking to save disk space.
""")
code("""
A5_PARTS = ['flac_T_aa', 'flac_D_aa', 'flac_E_aa']   # add 'flac_T_ab', ... for more training data
ZENODO = 'https://zenodo.org/records/14498691/files'

%cd {DATA}
# --- In-the-Wild ---
if not os.path.exists(f'{DATA}/release_in_the_wild/meta.csv'):
    !wget -q --show-progress -c https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip
    !unzip -q release_in_the_wild.zip && rm release_in_the_wild.zip

# --- ASVspoof 5 ---
os.makedirs(f'{DATA}/asvspoof5', exist_ok=True)
%cd {DATA}/asvspoof5
if not os.path.exists('ASVspoof5.train.tsv'):
    !wget -q --show-progress -c "{ZENODO}/ASVspoof5_protocols.tar.gz?download=1" -O ASVspoof5_protocols.tar.gz
    !tar -xzf ASVspoof5_protocols.tar.gz && rm ASVspoof5_protocols.tar.gz
for part in A5_PARTS:
    done_flag = f'.{part}.done'
    if os.path.exists(done_flag):
        continue
    !wget -q --show-progress -c "{ZENODO}/{part}.tar?download=1" -O {part}.tar
    !tar -xf {part}.tar && rm {part}.tar && touch {done_flag}
%cd /content/voice-spoofing-detection
!du -sh {DATA}/* ; df -h /content | tail -1
""")

md("""
## 3 · Build manifests

A manifest is a CSV list: file path, label (1 = real, 0 = fake), split, attack, group.
Check the printed counts: every split should have **both** bona fide and spoof files.
""")
code("""
!python scripts/prepare_manifests.py asvspoof5 --root {DATA}/asvspoof5 --out manifests/asvspoof5.csv
!python scripts/prepare_manifests.py itw --root {DATA}/release_in_the_wild --out manifests/itw.csv
""")

md("## 4 · Quick check — unit tests (should say `17 passed`)")
code("!python -m pytest -q 2>&1 | tail -2")

md("""
## 5 · E1 — LFCC-LCNN baseline

Checkpoints go to Google Drive (`WORK/runs/e1_lfcc_lcnn/`). If Colab disconnects, re-run steps 0–3
and this cell; training restarts from scratch, but finished runs are already safe on Drive.

Want a quick test first? Add `train.max_steps_per_epoch=50 train.epochs=1` to the `--set` list.
""")
code("""
!python train.py --config configs/e1_lfcc_lcnn.yaml --set out_dir={WORK}/runs
""")

md("""
## 6 · Phone / MP3 copies of In-the-Wild (Test E)

Makes 4,000-file balanced copies through MP3 (32 kbps), Opus (16 kbps) and the 8 kHz telephone band.
""")
code("""
!python scripts/make_coded_testsets.py --manifest manifests/itw.csv --split eval \\
    --out_dir {DATA}/coded/itw --codecs mp3_32k opus_16k tel8k --max_files 4000 --workers 2
""")

md("""
## 7 · Evaluate E1 on every test set

Calibration and the "not sure" threshold are fitted on ASVspoof 5 **dev** only (never on test data).
`--max_utts 8000` scores a balanced 8,000-clip sample per set to keep runs short; use `0` for the
final numbers in the report if time allows.
""")
code("""
RUN = f'{WORK}/runs/e1_lfcc_lcnn'
!python evaluate.py --ckpt {RUN}/best.pt --max_utts 8000 \\
    --calibrate manifests/asvspoof5.csv:dev \\
    --test a5_eval=manifests/asvspoof5.csv:eval itw=manifests/itw.csv:eval \\
           itw_mp3={DATA}/coded/itw/mp3_32k/manifest.csv \\
           itw_opus={DATA}/coded/itw/opus_16k/manifest.csv \\
           itw_tel={DATA}/coded/itw/tel8k/manifest.csv
import pandas as pd
pd.read_csv(f'{RUN}/results.csv')
""")

md("""
## 8 · E3, E4, E5 — XLS-R models

Same two commands, different config. XLS-R (1.2 GB) downloads automatically the first time.
Run **one experiment per session** if time is short; each result is saved to Drive.

| Config | Experiment |
|---|---|
| `e3_xlsr_aasist.yaml` | XLS-R + AASIST, no augmentation (main baseline) |
| `e4_xlsr_rawboost.yaml` | + RawBoost noise |
| `e5_xlsr_rawboost_codec.yaml` | + RawBoost + MP3/Opus/telephone (RQ2) |
""")
code("""
EXP = 'e3_xlsr_aasist'      # then 'e4_xlsr_rawboost', 'e5_xlsr_rawboost_codec'
!python train.py --config configs/{EXP}.yaml --set out_dir={WORK}/runs
RUN = f'{WORK}/runs/{EXP}'
!python evaluate.py --ckpt {RUN}/best.pt --max_utts 8000 --batch_size 32 \\
    --calibrate manifests/asvspoof5.csv:dev \\
    --test a5_eval=manifests/asvspoof5.csv:eval itw=manifests/itw.csv:eval \\
           itw_mp3={DATA}/coded/itw/mp3_32k/manifest.csv \\
           itw_opus={DATA}/coded/itw/opus_16k/manifest.csv \\
           itw_tel={DATA}/coded/itw/tel8k/manifest.csv
pd.read_csv(f'{RUN}/results.csv')
""")

md("## 8b · Compare all finished experiments")
code("""
import glob
rows = []
for f in sorted(glob.glob(f'{WORK}/runs/*/results.csv')):
    df = pd.read_csv(f); df.insert(0, 'experiment', f.split('/')[-2]); rows.append(df)
table = pd.concat(rows)
table.pivot(index='experiment', columns='test_set', values='EER_%').round(2)
""")

md("""
## 9 · Try the web app

Opens a temporary public link (valid ~72 h) you can share with your supervisor.
For a permanent link, deploy to Hugging Face Spaces (see README).
Stop the cell with the ■ button when done.
""")
code("""
BEST = f'{WORK}/runs/e1_lfcc_lcnn/best.pt'    # change to your best experiment
!VSD_CKPT={BEST} python app/app.py --share
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parents[1] / "notebooks" / "voice_spoofing_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
