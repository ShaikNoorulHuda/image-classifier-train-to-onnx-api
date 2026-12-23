import importlib
import io
import json

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torchvision import transforms

from imgclf.data import list_images, split
from imgclf.model import Classifier
from imgclf.onnx_tools import export, parity, quantize, run, size_mb
from imgclf.preprocess import MEAN, STD, preprocess


def image(w=320, h=240, seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_preprocess_matches_torchvision():
    tv = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize(MEAN.tolist(), STD.tolist())])
    for w, h in [(320, 240), (240, 333), (500, 500)]:
        img = image(w, h)
        assert np.abs(preprocess(img) - tv(img).numpy()).max() < 1e-5


def test_split_stratified_and_disjoint(tmp_path):
    for c in ("a", "b"):
        (tmp_path / c).mkdir()
        for i in range(20):
            image(32, 32, i).save(tmp_path / c / f"{i}.png")
    items, classes = list_images(tmp_path)
    tr, va, te = split(items)
    assert classes == ["a", "b"] and len(tr) + len(va) + len(te) == 40
    assert not ({p for p, _ in tr} & {p for p, _ in te})
    assert sorted(y for _, y in te) == [0, 0, 0, 1, 1, 1]


def test_export_parity_and_int8(tmp_path):
    torch.manual_seed(0)
    model = Classifier(3, pretrained=False).eval()
    fp32 = export(model, tmp_path / "m.onnx")
    x = np.stack([preprocess(image(seed=i)) for i in range(4)])
    p = parity(model, fp32, x)
    assert p["max_abs_diff"] < 1e-3 and p["top1_agreement"] == 1.0
    int8 = quantize(fp32, tmp_path / "m8.onnx", x)
    assert size_mb(int8) < size_mb(fp32) / 3
    assert run(int8, x).shape == (4, 3)


def test_api(tmp_path, monkeypatch):
    export(Classifier(3, pretrained=False), tmp_path / "m.onnx")
    (tmp_path / "labels.json").write_text(json.dumps(["cat", "dog", "fox"]))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.onnx"))
    monkeypatch.setenv("LABELS_PATH", str(tmp_path / "labels.json"))
    import imgclf.api as api
    importlib.reload(api)
    client = TestClient(api.app)
    buf = io.BytesIO()
    image().save(buf, "PNG")
    r = client.post("/predict", files={"file": ("x.png", buf.getvalue(), "image/png")}).json()
    assert len(r["predictions"]) == 3 and abs(sum(p["probability"] for p in r["predictions"]) - 1) < 1e-3
    assert client.post("/predict", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
