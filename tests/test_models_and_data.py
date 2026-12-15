import numpy as np
import pytest
import soundfile as sf
import torch

from vsd.augment import Augmenter, apply_codec, rawboost, supported_codecs
from vsd.data import SpoofDataset, fix_length, read_manifest, stratified_subset, write_manifest
from vsd.models import SpoofDetector, build_model

N = 64_600
CONFIGS = [
    {"frontend": {"name": "lfcc"}, "backend": {"name": "lcnn"}},
    {"frontend": {"name": "ssl", "pretrained": None}, "backend": {"name": "aasist_lite"}},
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=["lfcc_lcnn", "ssl_aasist"])
def test_model_shapes_and_grad(cfg):
    m = build_model(cfg)
    logits = m(torch.randn(2, N))
    assert logits.shape == (2, 2)
    SpoofDetector.score(logits).sum().backward()
    assert any(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_ssl_frontend_frozen_weights_do_not_change():
    m = build_model(CONFIGS[1])
    before = [p.clone() for p in m.frontend.ssl.parameters()]
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
    m(torch.randn(2, N)).sum().backward()
    opt.step()
    assert all(torch.equal(a, b) for a, b in zip(before, m.frontend.ssl.parameters()))
    assert abs(sum(m.frontend.layer_importance()) - 1) < 1e-6


def test_fix_length():
    x = np.arange(10, dtype=np.float32)
    assert len(fix_length(x, 25, False)) == 25
    assert np.array_equal(fix_length(x, 4, False), x[:4])


def test_rawboost_keeps_length_and_is_finite():
    x = np.random.randn(16000).astype(np.float32) * 0.1
    y = rawboost(x)
    assert y.shape == x.shape and np.isfinite(y).all()


@pytest.mark.skipif(not supported_codecs(), reason="ffmpeg codecs not available")
def test_codec_roundtrip_length():
    x = (np.random.randn(16000) * 0.1).astype(np.float32)
    c = supported_codecs()[0]
    assert apply_codec(x, c).shape == x.shape


def test_manifest_roundtrip_and_dataset(tmp_path):
    rows = []
    for i in range(6):
        p = tmp_path / f"{i}.wav"
        sf.write(p, (np.random.randn(8000) * 0.1).astype(np.float32), 16000)
        rows.append({"path": p.name, "label": i % 2, "dataset": "t", "split": "train",
                     "attack": "-" if i % 2 else "A01", "group": "g"})
    write_manifest(rows, tmp_path / "m.csv")
    back = read_manifest(tmp_path / "m.csv", split="train")
    assert len(back) == 6 and back[0]["path"].startswith(str(tmp_path))
    ds = SpoofDataset(back, N, train=True, augment=Augmenter(p_rawboost=1.0))
    wav, y, i = ds[0]
    assert wav.shape == (N,) and y in (0, 1)
    sub = stratified_subset(back, 0.34)  # 3 per stratum -> 1 each
    assert len(sub) == 2 and {r["label"] for r in sub} == {0, 1}


def test_frozen_ssl_checkpoint_is_small_and_reloads():
    from vsd.models import load_weights, weights_to_save
    m = build_model(CONFIGS[1])
    sd = weights_to_save(m)
    assert not any(k.startswith("frontend.ssl.") for k in sd)
    m2 = build_model(CONFIGS[1])
    m2.frontend.ssl.load_state_dict(m.frontend.ssl.state_dict())  # same "pretrained" weights
    load_weights(m2, sd)
    m.eval(); m2.eval()
    x = torch.randn(1, N)
    assert torch.allclose(m(x), m2(x), atol=1e-5)
