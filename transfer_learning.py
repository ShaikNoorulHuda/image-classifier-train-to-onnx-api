"""Transfer learning image classifier: fine-tune a pretrained ResNet-18 on your own image folders.

Expected layout (one sub-folder per class):
    data/
      train/<class_name>/*.jpg
      test/<class_name>/*.jpg

Usage:
    python transfer_learning.py train   --data data --epochs 10
    python transfer_learning.py predict --model model.pth --image some_image.jpg
"""
from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

TRANSFORMS = {
    "train": transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
    "test": transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
}


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """ResNet-18 with the backbone frozen and a new final layer sized to the number of classes."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new layer is trainable
    return model


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {p: datasets.ImageFolder(os.path.join(args.data, p), TRANSFORMS[p]) for p in ("train", "test")}
    loaders = {p: torch.utils.data.DataLoader(sets[p], batch_size=args.batch_size, shuffle=(p == "train"),
                                              num_workers=args.workers) for p in sets}
    classes = sets["train"].classes
    print(f"Classes: {classes} | train {len(sets['train'])} | test {len(sets['test'])} | device {device}")

    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.fc.parameters(), lr=args.lr, momentum=0.9)

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        for phase in ("train", "test"):
            model.train(phase == "train")
            loss_sum, correct = 0.0, 0
            for inputs, labels in loaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                loss_sum += loss.item() * inputs.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
            n = len(sets[phase])
            acc = correct / n
            print(f"epoch {epoch:>2} {phase:<5} loss {loss_sum / n:.4f} acc {acc:.4f}")
            if phase == "test" and acc > best_acc:
                best_acc = acc
                torch.save({"state_dict": model.state_dict(), "classes": classes}, args.out)
    print(f"Best test accuracy {best_acc:.4f}; model saved to {args.out}")


def predict(args: argparse.Namespace) -> None:
    from PIL import Image

    ckpt = torch.load(args.model, map_location="cpu")
    classes = ckpt["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    image = Image.open(args.image).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(TRANSFORMS["test"](image).unsqueeze(0)), dim=1)[0]
    top = probs.argmax().item()
    print(f"Predicted: {classes[top]} ({probs[top]:.1%})")
    for name, p in sorted(zip(classes, probs.tolist()), key=lambda t: -t[1]):
        print(f"  {name:<20} {p:.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=0.001)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--out", default="model.pth")
    t.add_argument("--no-pretrained", action="store_true", help="skip downloading ImageNet weights (testing)")
    p = sub.add_parser("predict")
    p.add_argument("--model", default="model.pth")
    p.add_argument("--image", required=True)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)


if __name__ == "__main__":
    main()
