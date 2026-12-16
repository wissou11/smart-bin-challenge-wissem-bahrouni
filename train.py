"""Train the model and keep its best version in model.pt.    Run: python train.py"""
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, build_model, eval_transform, save_model

# Your settings: change them, and write down what each change gives.
MODEL = "mobilenet_v3_small"        # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# TO_DO 5: data augmentation. With 100 images per class, this matters.
#   For now, training images are not changed at all. Build your own T.Compose([...]) with random changes,
#   and end it with the same ToTensor and Normalize as eval_transform (see model.py).
train_transform = eval_transform


def make_loaders(val_share=0.2, seed=2):
    """Keep 20% of each class for validation: images the model never trains on.
    That is only 100 images: a difference of 2 or 3 points between two trainings may be luck."""
    train_set = ImageFolder("data/train", transform=train_transform)
    val_set = ImageFolder("data/train", transform=eval_transform)
    assert train_set.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    rng, train_ids, val_ids = random.Random(seed), [], []
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(train_set.targets) if y == c]
        rng.shuffle(ids)
        n = int(len(ids) * val_share)
        val_ids += ids[:n]
        train_ids += ids[n:]
    return (DataLoader(Subset(train_set, train_ids), BATCH_SIZE, shuffle=True),
            DataLoader(Subset(val_set, val_ids), BATCH_SIZE))


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training images. Return the average loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        #   Reset the gradients, compute the outputs and the loss, backpropagate, update the weights.
        loss = None
        if loss is None:
            raise NotImplementedError("TO_DO 3 in train.py: write the training step")

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: add to `correct` the number of images whose highest output is the right class.
        raise NotImplementedError("TO_DO 4 in train.py: count the correct predictions")

    return correct / len(loader.dataset)


def main():
    torch.manual_seed(0)
    train_loader, val_loader = make_loaders()
    model = build_model(MODEL).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{MODEL} on {DEVICE}: {sum(p.numel() for p in trainable):,} parameters to train")
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        accuracy = evaluate(model, val_loader)
        kept = ""
        if accuracy > best:
            best, kept = accuracy, "  <- saved"
            save_model(model, MODEL)
        print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  validation accuracy {accuracy:.1%}  ({time.time() - start:.0f} s){kept}")
    print(f"Best validation accuracy: {best:.1%}. Now try it: streamlit run app.py")


if __name__ == "__main__":
    main()
