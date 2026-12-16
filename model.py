"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(name, pretrained=True):
    """Return the network `name` with 5 outputs, one per class."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1: adapt the network to our 5 classes.
    #   a) Replace its last layer by a new nn.Linear with len(CLASSES) outputs.
    #      ResNet-18 ends with model.fc, the two others with model.classifier[-1]. Use print(model) to look inside.
    #   b) Choose what to train: freeze everything except your new layer (fast), or leave more layers free (slower).
    #   Later, come back and change what you like: dropout, a bigger head, more free layers...
    raise NotImplementedError("TO_DO 1 in model.py: replace the last layer")

    return model


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2: images -> probabilities.
    #   a) Apply eval_transform to each image and stack the results into one batch.
    #   b) Give the batch to the model, then turn its outputs into probabilities that sum to 1 for each image.
    raise NotImplementedError("TO_DO 2 in model.py: compute the probabilities")


def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict()}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["name"], pretrained=False)
    model.load_state_dict(saved["weights"])
    return model.eval()
