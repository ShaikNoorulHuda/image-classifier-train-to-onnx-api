from __future__ import annotations

import random
import tarfile
import urllib.request
from pathlib import Path

FLOWERS_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def ensure_flowers(dest: str | Path = "data") -> Path:
    """TensorFlow flowers: 3,670 photos, 5 classes (CC-BY). Downloaded once."""
    dest = Path(dest)
    root = dest / "flower_photos"
    if not root.exists():
        dest.mkdir(parents=True, exist_ok=True)
        tgz = dest / "flower_photos.tgz"
        urllib.request.urlretrieve(FLOWERS_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(dest, filter="data")
        tgz.unlink()
    return root


def list_images(root: str | Path) -> tuple[list[tuple[Path, int]], list[str]]:
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = [(p, i) for i, c in enumerate(classes) for p in sorted((root / c).iterdir()) if p.suffix.lower() in EXTS]
    return items, classes


def split(items, seed: int = 0, val: float = 0.15, test: float = 0.15):
    """Stratified, deterministic train/val/test split."""
    by_class: dict[int, list] = {}
    for item in items:
        by_class.setdefault(item[1], []).append(item)
    rng = random.Random(seed)
    train, valid, tst = [], [], []
    for _, group in sorted(by_class.items()):
        group = group[:]
        rng.shuffle(group)
        nt, nv = int(len(group) * test), int(len(group) * val)
        tst += group[:nt]
        valid += group[nt:nt + nv]
        train += group[nt + nv:]
    return train, valid, tst
