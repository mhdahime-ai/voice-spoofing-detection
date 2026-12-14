"""Voice Spoofing Detector — web app (Gradio).

Upload or record a voice clip and get: Real / Fake / Not sure, the
probability that the voice is genuine, and whether the model trusts its own answer.

    VSD_CKPT=runs/e5_xlsr_rawboost_codec/best.pt python app/app.py           # local
    python app/app.py --share                                                 # public link from Colab

The same file works as a Hugging Face Space: put it at the Space root as app.py
with the vsd/ package and a checkpoint folder (see README, "Deploy the demo").
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT.parent):           # works from app/ in the repo and from a Space root
    if (p / "vsd").is_dir():
        sys.path.insert(0, str(p))
        break

import gradio as gr  # noqa: E402

from vsd.inference import Detector  # noqa: E402

DEFAULT_CKPT = os.environ.get("VSD_CKPT", "checkpoint/best.pt")
_detector: Detector | None = None

EXPLAIN = """
**How to read the result**
- **Real / Fake** — the model's decision.
- **Probability genuine** — 100% = certainly a real human voice, 0% = certainly machine-made.
- **Not sure** — the clip looks unlike anything the model was trained on, or the evidence is too
  weak either way. A human should check it.

This is a research prototype from an MSc AI project (University of East London).
Do not use it as the only check for security or legal decisions.
"""


def get_detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = Detector(DEFAULT_CKPT)
    return _detector


def analyse(audio):
    if audio is None:
        return "Please upload or record a clip first.", None, ""
    sr, wav = audio
    try:
        v = get_detector().score(wav, sr)
    except ValueError as e:
        return f"⚠️ {e}", None, ""
    icon = {"Real": "✅", "Fake": "🚨", "Not sure": "❓"}[v.decision]
    trust = {True: "Yes", False: "No — unusual audio", None: "n/a (no threshold saved)"}[v.trusted]
    headline = f"## {icon} {v.decision}"
    details = (f"| Detail | Value |\n|---|---|\n"
               f"| Probability genuine | {100 * v.bona_fide_probability:.1f}% |\n"
               f"| Model trusts this answer | {trust} |\n"
               f"| Score (LLR) | {v.llr:+.2f} |\n"
               f"| Clip length | {v.duration_s:.1f} s ({v.segments} window{'s' if v.segments > 1 else ''}) |\n"
               f"| Model | {get_detector().name} |")
    return headline, {"Real voice": v.bona_fide_probability, "Machine-made": 1 - v.bona_fide_probability}, details


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Voice Spoofing Detector") as demo:
        gr.Markdown("# Voice Spoofing Detector\nIs this voice a real person, or AI-generated?")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Voice clip")
                btn = gr.Button("Analyse", variant="primary")
            with gr.Column():
                headline = gr.Markdown()
                probs = gr.Label(label="Probability", num_top_classes=2)
                details = gr.Markdown()
        gr.Markdown(EXPLAIN)
        btn.click(analyse, inputs=audio, outputs=[headline, probs, details], api_name="analyse")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public link (Colab)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_ui().launch(share=a.share, server_port=a.port)
