"""End to end: train head on frozen ResNet-18 features, export ONNX, check parity, quantize, benchmark.

    python -m imgclf.pipeline                         # downloads the flowers dataset to ./data
    python -m imgclf.pipeline --data path/to/folders  # any folder-per-class dataset
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import __version__
from .data import ensure_flowers, list_images, split
from .model import Classifier
from .onnx_tools import export, latency_ms, parity, quantize, run, size_mb
from .preprocess import MEAN, STD, preprocess

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)), transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), transforms.Normalize(MEAN.tolist(), STD.tolist())])


def eval_tf(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(preprocess(img))


class Images(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label


@torch.no_grad()
def features(backbone, items, transform, views: int = 1, workers: int = 4):
    feats, labels = [], []
    for _ in range(views):
        for x, y in DataLoader(Images(items, transform), batch_size=64, num_workers=workers):
            feats.append(backbone(x))
            labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def train_head(xtr, ytr, xva, yva, classes: int, epochs: int = 60, seed: int = 0) -> tuple[nn.Linear, float]:
    torch.manual_seed(seed)
    head = nn.Linear(xtr.shape[1], classes)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    best, best_state = -1.0, None
    for _ in range(epochs):
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            nn.functional.cross_entropy(head(xtr[idx]), ytr[idx], label_smoothing=0.1).backward()
            opt.step()
        with torch.no_grad():
            acc = (head(xva).argmax(1) == yva).float().mean().item()
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best


def stack(items) -> np.ndarray:
    return np.stack([preprocess(Image.open(p)) for p, _ in items])


def main(data: str | None = None, out: str = "artifacts", views: int = 3, seed: int = 0) -> dict:
    root = Path(data) if data else ensure_flowers("data")
    items, classes = list_images(root)
    train, valid, test = split(items, seed)
    out = Path(out)
    out.mkdir(exist_ok=True)
    torch.manual_seed(seed)

    model = Classifier(len(classes)).eval()
    t0 = time.perf_counter()
    xtr, ytr = features(model.backbone, train, TRAIN_TF, views)
    xva, yva = features(model.backbone, valid, eval_tf)
    xte, yte = features(model.backbone, test, eval_tf)
    head, val_acc = train_head(xtr, ytr, xva, yva, len(classes), seed=seed)
    model.head.load_state_dict(head.state_dict())
    train_s = time.perf_counter() - t0
    with torch.no_grad():
        torch_acc = (model.head(xte).argmax(1) == yte).float().mean().item()

    fp32, int8 = out / "model.onnx", out / "model.int8.onnx"
    export(model, fp32)
    x_test = stack(test)
    y_test = np.array([y for _, y in test])
    par = parity(model, fp32, x_test[:64])
    rng = np.random.default_rng(seed)
    calib = stack([train[i] for i in rng.choice(len(train), 200, replace=False)])
    quantize(fp32, int8, calib)
    logits32, logits8 = run(fp32, x_test), run(int8, x_test)

    result = {
        "version": __version__, "dataset": str(root.name), "classes": classes,
        "split": {"train": len(train), "val": len(valid), "test": len(test)},
        "train_seconds_cpu": round(train_s, 1), "val_accuracy": round(val_acc, 4),
        "test_accuracy": {"pytorch_fp32": round(torch_acc, 4),
                          "onnx_fp32": round(float((logits32.argmax(1) == y_test).mean()), 4),
                          "onnx_int8": round(float((logits8.argmax(1) == y_test).mean()), 4)},
        "int8_vs_fp32_top1_agreement": round(float((logits32.argmax(1) == logits8.argmax(1)).mean()), 4),
        "onnx_parity": par,
        "size_mb": {"onnx_fp32": size_mb(fp32), "onnx_int8": size_mb(int8)},
        "cpu_latency_ms_batch1": {"onnx_fp32": latency_ms(fp32), "onnx_int8": latency_ms(int8)},
        "cpu": platform.processor() or platform.machine(),
    }
    (out / "labels.json").write_text(json.dumps(classes), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--views", type=int, default=3, help="augmented views per training image")
    args = ap.parse_args()
    print(json.dumps(main(args.data, args.out, args.views), indent=2))
