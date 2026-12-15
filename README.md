# Voice Spoofing Detection — generalisation to unseen attacks and channels

MSc Artificial Intelligence placement project, University of East London.
Student: Mit Dahime · Supervisor: Dr Nadeem Qazi

**Question:** voice-spoofing detectors score below 1% error in the lab, but how much of that
survives on real-world deepfakes and phone / compressed audio — and can training with
simulated phone and codec audio close the gap?

**What you get at the end**
1. Experiments: three detectors trained on ASVspoof 5, tested on In-the-Wild and on MP3 /
   Opus / telephone copies (RQ1), with and without channel augmentation (RQ2), plus calibration
   and a "not sure" flag (RQ4).
2. Software: a **web app** (upload or record a clip → Real / Fake / Not sure) and a **REST API**.

```
waveform ──► front-end ──────────────► back-end ─────► logits ─► score (bona fide log-odds)
             LFCC | Sinc | XLS-R          LCNN | AASIST-lite        │
             (weighted layer sum)                                   ├─► calibration → probability
                                                                    └─► energy → "trusted?" flag
```

## Where to start

| You want to… | Do this |
| --- | --- |
| Run experiments while you are with the laptop | Open `notebooks/voice_spoofing_colab.ipynb` in Google Colab (T4 GPU) and run top to bottom |
| Run long experiments unattended (laptop closed) | Import `notebooks/voice_spoofing_kaggle.ipynb` into Kaggle, set `EXP`, then **Save Version → Save & Run All** |
| Check the code works on any laptop (1 min, no data) | "Quick start" below |
| Show the software | Notebook step 9, or "Deploy the demo" below |

## Quick start (no dataset, ~1 min on CPU)

```bash
pip install -r requirements.txt          # needs ffmpeg on PATH for codec augmentation
python -m pytest -q                      # 18 tests
python scripts/make_synthetic_data.py --out data/synthetic --n 120
python train.py --config configs/smoke_test.yaml
python evaluate.py --ckpt runs/smoke_test/best.pt \
    --test synth=data/synthetic/manifest.csv:eval --calibrate data/synthetic/manifest.csv:dev
VSD_CKPT=runs/smoke_test/best.pt python app/app.py      # opens the web app at http://127.0.0.1:7860
```

The synthetic data is **not speech** — it only proves the pipeline runs end to end.

## Data

| Dataset | Use | How to get it |
| --- | --- | --- |
| ASVspoof 5 | train / dev / in-domain test | Zenodo record 14498691 — download only some parts (`flac_T_aa` ≈ 20% of training data) |
| In-the-Wild | real-world test | `release_in_the_wild.zip` from `huggingface.co/datasets/mueller91/In-The-Wild` |
| MP3 / Opus / telephone copies | channel test (Test E) | `scripts/make_coded_testsets.py` |
| MLAAD | multilingual test / RQ3 (stretch) | `huggingface.co/datasets/mueller91/MLAAD` |

All datasets become one CSV **manifest** each (`path,label,dataset,split,attack,group`, label 1 = bona fide)
via `scripts/prepare_manifests.py`. The ASVspoof 5 parser writes only files whose audio is present,
so downloading more parts automatically gives more training data.

## Experiments

| Config | Experiment | RQ | Status |
| --- | --- | --- | --- |
| `e1_lfcc_lcnn.yaml` | LFCC + LCNN | RQ1 | core |
| `e3_xlsr_aasist.yaml` | XLS-R 300M (frozen) + AASIST-lite | RQ1 | core |
| `e4_xlsr_rawboost.yaml` | E3 + RawBoost | RQ2 | core |
| `e5_xlsr_rawboost_codec.yaml` | E3 + RawBoost + MP3/Opus/telephone | RQ2 | core |
| `e2_aasist.yaml` | Sinc + AASIST-lite | RQ1 | stretch |
| `e6_xlsr_mlaad_mix.yaml` | E5 + MLAAD families mixed in | RQ3 | stretch |
| `e7_xlsr_bigger_backend.yaml` | wider back-end, no extra data | RQ3 control | stretch |

```bash
python train.py --config configs/e3_xlsr_aasist.yaml --set out_dir=/content/drive/MyDrive/voice-spoofing/runs
python evaluate.py --ckpt <run>/best.pt --calibrate manifests/asvspoof5.csv:dev --max_utts 8000 \
    --test a5_eval=manifests/asvspoof5.csv:eval itw=manifests/itw.csv:eval itw_tel=<coded>/tel8k/manifest.csv
```

**Interrupted runs resume automatically:** run the same `train.py` command again and it continues from
`last.pt` (the last finished epoch). `train.max_hours=9` pauses cleanly before a time limit.
Checkpoints leave out the frozen XLS-R weights (re-downloaded from Hugging Face), so they are a few MB.

`evaluate.py` writes `results.csv` (EER + 95% bootstrap CI, minDCF, actDCF, Cllr, % flagged untrusted),
per-utterance scores, per-attack / per-group breakdowns, `calibration.json` and `ood_threshold.json`
(the last two are used by the web app).

## The software

**Web app** (`app/app.py`, Gradio): upload or record a clip → **Real / Fake / Not sure**, probability
the voice is genuine, and whether the model trusts its answer. Long clips are split into 4-second windows.

```bash
VSD_CKPT=<run>/best.pt python app/app.py            # local
VSD_CKPT=<run>/best.pt python app/app.py --share    # temporary public link (from Colab)
```

**REST API** (`api/app.py`, FastAPI):

```bash
VSD_CKPT=<run>/best.pt uvicorn api.app:app --port 8000
curl -F "file=@clip.wav" localhost:8000/score
# {"decision": "Real", "bona_fide_probability": 0.97, "llr": 3.4, "trusted": true, ...}
```

### Deploy the demo (permanent link, free)

1. Create a new **Gradio** Space on huggingface.co.
2. Upload: `app/app.py` (as `app.py`), the `vsd/` folder, `requirements.txt`, and a folder
   `checkpoint/` containing `best.pt`, `calibration.json`, `ood_threshold.json` from your best run.
3. The Space builds and gives a link like `https://huggingface.co/spaces/<user>/voice-spoof-detector`.

An XLS-R checkpoint runs on the free CPU Space but takes a few seconds per clip.

## Layout

```
vsd/data.py          manifests, audio loading, crop/pad, balanced sampling, subsets
vsd/augment.py       RawBoost-style noise + ffmpeg codec simulation (mp3, opus, amr-nb, 8 kHz)
vsd/models/          LFCC / Sinc / XLS-R front-ends; LCNN / AASIST-lite back-ends; build_model()
vsd/metrics.py       EER, minDCF, actDCF, Cllr, bootstrap CI
vsd/calibration.py   logistic calibration (scores → LLRs), energy-based OOD flag
vsd/inference.py     load a run folder and score one clip (used by the app and API)
train.py / evaluate.py
app/app.py           web app      api/app.py   REST API
notebooks/           Colab workflow + unattended Kaggle run (generated by scripts/build_*notebook.py)
scripts/             manifest builders, coded test sets, synthetic smoke data
configs/             one YAML per experiment
```

## Known simplifications — state these in the report

- **AASIST-lite** is a reduced re-implementation (fewer graph layers). For numbers compared with
  published AASIST results, port the official `clovaai/aasist` model behind the same interface.
- **RawBoost** here is a simplified version of the three algorithms.
- **DCF cost parameters** in `vsd/metrics.py` follow ASVspoof 5 Track 1 as understood at the
  time of writing; confirm against the official evaluation package.
- Training uses part of ASVspoof 5 (one of five training parts by default) because of Colab limits.
- **AMR-NB** needs an ffmpeg built with `libopencore_amrnb`; unsupported codecs are skipped with a warning.

## Conventions

Label 1 = bona fide, 0 = spoof. Higher score = more bona fide. Never tune or calibrate on a test set.
