# Image Classification with Transfer Learning (PyTorch ResNet-18)

Trains an image classifier on any folder of labelled images by fine-tuning an
ImageNet-pretrained ResNet-18: the convolutional backbone stays frozen and only a new
final layer is trained, so it works with a few hundred images and a laptop GPU or CPU.

## Architecture

```mermaid
flowchart LR
    I["Image folders<br/>train/ and test/, one folder per class"] --> A["Augment + normalise<br/>random crop · flip"]
    A --> R["ResNet-18 backbone<br/>ImageNet weights, frozen"]
    R --> H["New linear head<br/>sized to your classes"]
    H --> T["Train head with SGD<br/>keep best test accuracy"]
    T --> C[("model.pth<br/>weights + class names")]
    C --> P["predict: image → class + probabilities"]
    style H fill:#0b5d63,color:#fff,stroke:#08454a
```

## Tools and technology

| Area | Technology |
|---|---|
| Deep learning | PyTorch, torchvision (`resnet18`, `ImageFolder`, transforms) |
| Technique | Transfer learning: frozen pretrained backbone, new classification head |
| Training | Cross-entropy loss, SGD with momentum, CUDA when available |
| Inference | Softmax probabilities per class, class names stored in the checkpoint |

## Run

```bash
pip install -r requirements.txt
python transfer_learning.py train --data path/to/images --epochs 10
python transfer_learning.py predict --model model.pth --image photo.jpg
```

Folder layout: `images/train/<class>/*.jpg` and `images/test/<class>/*.jpg`
(the original experiment used butterflies, cats and dogs).

## Notes

This rewrite fixes two bugs in the first version: the final layer was never resized to
the number of classes (it trained a 1,000-way ImageNet head), and prediction mixed two
different models. Class names are now saved with the weights, so predictions always map
to the right labels.

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
