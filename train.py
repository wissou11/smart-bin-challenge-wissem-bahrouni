"""Train the model.

    python train.py                     one quick training (400 images, 100 for validation), best epoch saved in model.pt
    python train.py --cv --name idea1   5 trainings, to compare ideas fairly. Writes in results/, does not touch model.pt
    python train.py --final             the model to submit: trained on the 500 images, saved in model.pt

Options to compare: --model  --head  --augment  --phases  --epochs  --mix  --smoothing  --views      (python train.py --help)
"""
import argparse
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset, default_collate
from torchvision import transforms as T
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder

from model import CLASSES, HEADS, IMAGE_SIZE, MODELS, VIEWS, build_model, eval_transform, predict, save_model

# Default settings: the simplest model, our starting point. The options of the command line replace them.
MODEL = "mobilenet_v3_small"        # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = [6, 8, 12]                 # number of epochs of phase 1, 2 and 3
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
RESULTS = Path("results")

# Fine-tuning in three phases (lecture 3). A part that is not listed is frozen.
# The head is new: it learns fast. The pretrained layers move slowly, so they do not forget ImageNet.
PHASES = [
    {"head": 1e-3},
    {"late": 1e-4, "head": 1e-3},
    {"early": 1e-5, "middle": 1e-4, "late": 1e-4, "head": 1e-3},
]


class ColourCast:
    """Multiply red, green and blue by three random numbers: imitates the blue, pink and yellow lights of the photos."""

    def __init__(self, strength=0.2):
        self.strength = strength

    def __call__(self, image):
        gains = 1 + self.strength * (2 * torch.rand(3, 1, 1) - 1)
        return (image * gains).clamp(0, 1)


# TO_DO 5: data augmentation. Every change keeps the material recognisable: waste has no "right way up".
augment_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0)),                                  # zoom: shows the texture
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomApply([T.RandomRotation((90, 90))]),                                        # quarter turn: no black corners
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.ToTensor(),
    ColourCast(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# Against overfitting: mix the photos of a batch two by two, and mix their labels in the same proportions.
# The model never sees the same image twice, so it cannot learn the photos by heart.
MIXES = {
    "none": None,
    "cutmix": v2.CutMix(num_classes=len(CLASSES)),      # paste a rectangle of one photo on another: textures stay intact
    "mixup": v2.MixUp(alpha=0.2, num_classes=len(CLASSES)),     # blend two photos, like a transparent layer
}


def make_folds(targets, n_folds=5, seed=2):
    """Cut the images into 5 groups with the same number of images of each class."""
    rng, folds = random.Random(seed), [[] for _ in range(n_folds)]
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(targets) if y == c]
        rng.shuffle(ids)
        for k in range(n_folds):
            folds[k] += ids[k::n_folds]
    return folds


def make_loader(ids, training, augment=False, mix="none"):
    data = ImageFolder("data/train", transform=augment_transform if training and augment else eval_transform)
    assert data.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    collate = default_collate
    if training and mix != "none":
        def collate(batch):
            return MIXES[mix](*default_collate(batch))
    return DataLoader(Subset(data, ids), BATCH_SIZE, shuffle=training, collate_fn=collate)


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training images. Return the average loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        optimizer.zero_grad()               # 1. forget the gradients of the previous batch
        outputs = model(images)             # 2. forward pass
        loss = loss_fn(outputs, labels)     # 3. how wrong are we?
        loss.backward()                     # 4. backpropagation: one gradient per weight
        optimizer.step()                    # 5. move the weights to reduce the loss

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: the prediction is the class with the highest output.
        correct += (model(images).argmax(dim=1) == labels).sum().item()

    return correct / len(loader.dataset)


def fit(args, train_ids, val_ids=None, keep_best=False):
    """Train one model with the chosen phases and return it. keep_best: save the best validation epoch in model.pt."""
    torch.manual_seed(0)
    model = build_model(args.model, head=args.head).to(DEVICE)
    model.views = args.views
    train_loader = make_loader(train_ids, training=True, augment=args.augment, mix=args.mix)
    val_loader = make_loader(val_ids, training=False) if val_ids else None
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.smoothing)

    best = -1.0
    for number, (rates, epochs) in enumerate(zip(PHASES[:args.phases], args.epochs), start=1):
        model.set_trainable(list(rates))
        groups = [{"params": getattr(model, part).parameters(), "lr": lr} for part, lr in rates.items()]
        optimizer = torch.optim.AdamW(groups)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)      # smaller and smaller steps
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"phase {number}: training {', '.join(rates)} ({trainable:,} parameters)")
        for epoch in range(1, epochs + 1):
            start = time.time()
            line = f"  epoch {epoch:2}/{epochs}  loss {train_one_epoch(model, train_loader, optimizer, loss_fn):.3f}"
            schedule.step()
            if val_loader:
                accuracy = evaluate(model, val_loader)
                line += f"  validation accuracy {accuracy:.1%}"
                if keep_best and accuracy > best:
                    best = accuracy
                    save_model(model, args.model)
                    line += "  <- saved"
            print(f"{line}  ({time.time() - start:.0f} s)", flush=True)
    if keep_best:
        print(f"Best validation accuracy: {best:.1%}. Now try it: streamlit run app.py")
    return model


def cross_validate(args, folds, samples):
    """Each image is predicted once, by a model that never saw it: 500 validation images instead of 100.
    We use the last epoch, not the best one: choosing the best epoch on the validation images would flatter the score."""
    rows, scores = [], {v: [] for v in VIEWS}
    start = time.time()
    for k, val_ids in enumerate(folds):
        print(f"\n--- fold {k + 1}/{len(folds)}")
        model = fit(args, [i for fold in folds if fold is not val_ids for i in fold], val_ids)
        images = [Image.open(samples[i][0]).convert("RGB") for i in val_ids]
        truth = torch.tensor([samples[i][1] for i in val_ids])
        for views in VIEWS:
            model.views = views
            p = torch.cat([predict(model, images[i:i + 32]) for i in range(0, len(images), 32)])
            scores[views].append((p.argmax(dim=1) == truth).float().mean().item())
            if views == args.views:
                rows += [{"file": Path(samples[i][0]).as_posix(), "true": CLASSES[samples[i][1]],
                          "predicted": CLASSES[q.argmax()], "confidence": round(q.max().item(), 3)}
                         for i, q in zip(val_ids, p)]

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"{args.name}_predictions.csv", index=False)
    full, multi = (torch.tensor(scores[v]) for v in VIEWS)
    row = {"name": args.name, "model": args.model, "head": args.head, "augment": args.augment, "mix": args.mix, "smoothing": args.smoothing, "phases": args.phases,
           "epochs": "+".join(map(str, args.epochs[:args.phases])), "views": args.views,
           "accuracy_full": round(full.mean().item(), 4), "accuracy_multi": round(multi.mean().item(), 4),
           "spread": round((full if args.views == "full" else multi).std().item(), 4),
           "minutes": round((time.time() - start) / 60, 1)}
    table, path = pd.DataFrame([row]), RESULTS / "experiments.csv"
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        for column, value in [("mix", "none"), ("smoothing", 0.0)]:        # experiments made before these options
            if column not in old:
                old[column] = value
        table = pd.concat([old[old["name"].astype(str) != args.name], table], ignore_index=True)
    table = table[list(row)]
    table.to_csv(path, index=False)
    print(f"\n{args.name}: {full.mean():.1%} with one view, {multi.mean():.1%} with several views")
    print("\nAll our experiments:")
    print(table.drop(columns=["epochs", "minutes"]).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Train the Smart Bin model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cv", action="store_true", help="5 trainings to measure an idea; model.pt does not change")
    mode.add_argument("--final", action="store_true", help="train on the 500 images and save model.pt")
    parser.add_argument("--name", default="test", help="name of the experiment in results/experiments.csv")
    parser.add_argument("--model", choices=MODELS, default=MODEL)
    parser.add_argument("--head", choices=HEADS, default="simple", help="texture = middle + deep features")
    parser.add_argument("--augment", action="store_true", help="random changes of the training images")
    parser.add_argument("--phases", type=int, choices=[1, 2, 3], default=1, help="1 = head only, 3 = whole network")
    parser.add_argument("--epochs", type=int, nargs=3, default=EPOCHS, metavar=("P1", "P2", "P3"))
    parser.add_argument("--mix", choices=list(MIXES), default="none", help="mix the training photos two by two")
    parser.add_argument("--smoothing", type=float, default=0.0, help="label smoothing, for example 0.1: be less certain")
    parser.add_argument("--views", choices=VIEWS, default="full", help="multi = average 4 views of each image")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.name):
        parser.error("--name: only letters, digits, - and _")
    if min(args.epochs) < 1:
        parser.error("--epochs: at least 1 epoch per phase")

    if not 0 <= args.smoothing < 1:
        parser.error("--smoothing: between 0 and 1")

    print(f"{args.model} on {DEVICE}, {args.head} head, augmentation {'on' if args.augment else 'off'}, {args.phases} phase(s)")
    data = ImageFolder("data/train")
    folds = make_folds(data.targets)
    if args.cv:
        cross_validate(args, folds, data.samples)
    elif args.final:
        model = fit(args, list(range(len(data))))
        save_model(model, args.model)
        print("model.pt is ready, trained on the 500 images. Now submit it: streamlit run app.py")
    else:
        fit(args, [i for fold in folds[1:] for i in fold], folds[0], keep_best=True)


if __name__ == "__main__":
    main()
