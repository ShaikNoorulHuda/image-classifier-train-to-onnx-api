"""ONNX export, parity check, static int8 quantization and CPU benchmarks."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process


def export(model: torch.nn.Module, path: str | Path, opset: int = 18) -> Path:
    """torch.export-based (dynamo) exporter with a dynamic batch dimension, weights inlined in one file."""
    model.eval()
    torch.onnx.export(model, (torch.randn(1, 3, 224, 224),), str(path), input_names=["image"], output_names=["logits"],
                      dynamic_shapes=({0: torch.export.Dim("batch")},), opset_version=opset, dynamo=True,
                      external_data=False, verbose=False)
    return Path(path)


def session(path: str | Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run(path_or_sess, x: np.ndarray, batch: int = 32) -> np.ndarray:
    sess = session(path_or_sess) if isinstance(path_or_sess, (str, Path)) else path_or_sess
    return np.concatenate([sess.run(None, {"image": x[i:i + batch]})[0] for i in range(0, len(x), batch)])


@torch.no_grad()
def parity(model: torch.nn.Module, path: str | Path, x: np.ndarray) -> dict:
    ref = model.eval()(torch.from_numpy(x)).numpy()
    out = run(path, x)
    return {"max_abs_diff": float(np.abs(ref - out).max()),
            "top1_agreement": float((ref.argmax(1) == out.argmax(1)).mean())}


class _Reader(CalibrationDataReader):
    def __init__(self, arrays):
        self._it = iter([{"image": a[None]} for a in arrays])

    def get_next(self):
        return next(self._it, None)


def quantize(fp32: str | Path, out: str | Path, calibration: np.ndarray) -> Path:
    """Static post-training quantization (QDQ, per-channel int8 weights) calibrated on real images.

    Activations are uint8 (U8S8): on x86 this hits the fast VNNI/AVX2 integer kernels. Measured here, signed
    int8 activations (S8S8) were *slower* than fp32 (10.9 ms vs 8.8 ms); U8S8 was 2.4x faster at the same accuracy.
    """
    pre = Path(str(out) + ".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(out), _Reader(calibration), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    pre.unlink(missing_ok=True)
    return Path(out)


def latency_ms(path: str | Path, runs: int = 200) -> dict:
    sess = session(path)
    x = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"image": x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"image": x})
        t.append((time.perf_counter() - t0) * 1000)
    return {"p50": round(float(np.percentile(t, 50)), 2), "p95": round(float(np.percentile(t, 95)), 2)}


def size_mb(path: str | Path) -> float:
    return round(os.path.getsize(path) / 1e6, 1)
