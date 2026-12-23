# Image Classifier: Train, Export to ONNX, Quantize, Serve

The full path from a folder of images to a fast, small production model. It fine-tunes an
ImageNet ResNet-18, exports it to **ONNX** (and checks that the export gives the same answers as PyTorch),
applies **static int8 quantization** calibrated on real images, measures accuracy, size and CPU latency
for every variant, and serves the winner with **FastAPI + ONNX Runtime**. No PyTorch is needed at
serving time.

This replaces my 2024 transfer-learning script, which stopped at a `.pth` file. Today the hard,
valuable part is getting a model into production cheaply, and proving it still behaves the same
after each optimisation step.

## Architecture

```mermaid
flowchart LR
    D[("Image folders<br/>one per class")] --> S["Stratified split<br/>train · val · test"]
    S --> F["ResNet-18 features<br/>3 augmented views"]
    F --> H["Linear head<br/>best val epoch"]
    H --> X["ONNX export<br/>torch.export · dynamic batch"]
    X --> P{"Parity check<br/>vs PyTorch"}
    P --> Q["Static int8 quantization<br/>QDQ · per-channel · calibrated"]
    Q --> B["Benchmark<br/>accuracy · size · p50/p95"]
    Q --> API["FastAPI + ONNX Runtime<br/>no PyTorch in the image"]
    style Q fill:#0b5d63,color:#fff,stroke:#08454a
```

## Results

TensorFlow flowers dataset (3,670 photos, 5 classes), split 2,576 / 547 / 547. Measured on a laptop CPU
(Intel Raptor Lake), batch size 1, 200 runs (`artifacts/results.json`).

| Model | Test accuracy | Size | CPU latency p50 / p95 |
|---|---|---|---|
| PyTorch fp32 | 89.6% | n/a | n/a |
| ONNX fp32 | 89.6% | 44.8 MB | 7.95 / 8.82 ms |
| **ONNX int8** | **89.6%** | **11.4 MB** | **2.78 / 3.41 ms** |

- **Export parity:** max absolute logit difference 5 × 10⁻⁶, 100% top-1 agreement with PyTorch.
- **Quantization:** 3.9× smaller and 2.9× faster with no accuracy loss. It agrees with fp32 on 98.4% of
  test images, and the disagreements cancel out in accuracy.
- **Lesson worth knowing:** with *signed* int8 activations (S8S8), the int8 model was **slower** than fp32
  (10.9 ms vs 8.8 ms) on this CPU. Switching to *unsigned* activations (U8S8) uses x86's fast integer
  kernels. Always benchmark a quantized model; smaller doesn't automatically mean faster.
- Training on CPU took 2.7 minutes, because the backbone is frozen and its features are computed once.

## Tools and technology

| Area | Technology |
|---|---|
| Training | PyTorch, torchvision ResNet-18 (ImageNet weights), frozen-backbone feature caching, AdamW, label smoothing |
| Export | `torch.onnx.export(dynamo=True)` (torch.export based), opset 18, dynamic batch axis |
| Optimisation | ONNX Runtime static post-training quantization: QDQ, per-channel int8 weights, uint8 activations, 200-image calibration |
| Validation | Logit parity check, accuracy on the same test split for all 3 variants, p50/p95 latency |
| Serving | FastAPI + ONNX Runtime + numpy/PIL preprocessing (the same function the evaluation uses, so no train/serve skew) |
| Packaging | Slim Docker image with no PyTorch, running as a non-root user |
| Testing | pytest: preprocessing equals torchvision exactly, stratified split, export parity, int8 size, API errors (415/400) |

## Run

```bash
pip install -r requirements.txt
python -m imgclf.pipeline                        # downloads flowers, trains, exports, quantizes, benchmarks
python -m imgclf.pipeline --data my_images/      # any folder-per-class dataset
uvicorn imgclf.api:app                           # POST /predict (multipart image)
pytest

docker build -t flower-classifier . && docker run -p 8000:8000 flower-classifier
```

Example response from the int8 model on a held-out photo:

```json
{"predictions": [{"label": "daisy", "probability": 0.923}, {"label": "sunflowers", "probability": 0.0404},
                 {"label": "roses", "probability": 0.0134}], "inference_ms": 5.25, "model": "model.int8.onnx"}
```

## Next steps

On the same test split, CLIP zero-shot reaches 93.8% with no training and a CLIP linear probe 96.2%
(see [image-semantic-search-clip](https://github.com/ShaikNoorulHuda/image-semantic-search-clip)). The
natural next step is to export the CLIP image encoder plus a linear head through this same ONNX and int8
pipeline, and to unfreeze the last ResNet block on a GPU for a stronger supervised baseline.

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
