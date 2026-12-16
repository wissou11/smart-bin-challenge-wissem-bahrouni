"""The model: which network, how images enter it, how it is saved.

Our idea: "a material is a texture, not an object".
ImageNet networks know objects (a bottle), but a bottle can be glass or plastic. Deep layers see the object, middle layers
see textures. The "texture" head reads both. The "simple" head is the usual transfer learning, to compare with.
"""
import torch
import torchvision
from PIL import ImageOps
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0",
          "efficientnet_b1", "efficientnet_b2"]                     # b1 and b2: allowed by our professor
HEADS = ["simple", "texture"]
VIEWS = ["full", "multi"]
IMAGE_SIZE = 224

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class SimpleHead(nn.Module):
    """Usual transfer learning: average pooling of the deep features, then the classifier with a new last layer."""

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, middle, deep):
        return self.classifier(deep.mean(dim=(2, 3)))


class TextureHead(nn.Module):
    """Middle features (textures) + deep features (objects), each with average AND max pooling.
    Average = what the whole photo looks like. Max = the strongest clue, even a small one (a reflection on glass)."""

    def __init__(self, middle_channels, deep_channels, dropout=0.4):
        super().__init__()
        # The two depths have very different scales: LayerNorm puts them at the same level.
        self.norm_middle = nn.LayerNorm(2 * middle_channels)
        self.norm_deep = nn.LayerNorm(2 * deep_channels)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(2 * (middle_channels + deep_channels), len(CLASSES))

    def forward(self, middle, deep):
        def pool(x):
            return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        features = torch.cat([self.norm_middle(pool(middle)), self.norm_deep(pool(deep))], dim=1)
        return self.linear(self.dropout(features))


class WasteNet(nn.Module):
    """A pretrained network cut in three parts (early, middle, late), followed by our head."""

    def __init__(self, early, middle, late, head):
        super().__init__()
        self.early, self.middle, self.late, self.head = early, middle, late, head
        self.views = "full"         # how predict() looks at an image: see make_views

    def features(self, x):
        middle = self.middle(self.early(x))
        return middle, self.late(middle)

    def forward(self, x):
        return self.head(*self.features(x))

    def set_trainable(self, parts):
        """Freeze everything except the parts in the list, for example ["late", "head"]."""
        for name, part in self.named_children():
            for p in part.parameters():
                p.requires_grad = name in parts

    def train(self, mode=True):
        """requires_grad=False is not enough to freeze: in train mode, BatchNorm still updates its mean and variance.
        Our batches are small, so we keep the ImageNet statistics everywhere."""
        super().train(mode)
        if mode:
            for part in self.children():
                if not any(p.requires_grad for p in part.parameters()):
                    part.eval()
            for layer in self.modules():
                if isinstance(layer, _BatchNorm):
                    layer.eval()
        return self


def build_model(name, pretrained=True, head="simple"):
    """Return the network `name` with 5 outputs, one per class."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    if head not in HEADS:
        raise ValueError(f"Choose one of {HEADS}")
    net = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1 a) New last layer: 1000 ImageNet classes -> our 5 classes. We also cut the network in three parts.
    if name == "resnet18":
        early = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
        middle, late = net.layer3, net.layer4
        middle_channels, deep_channels = 256, 512
        classifier = nn.Linear(net.fc.in_features, len(CLASSES))
    else:
        cut_1, cut_2, middle_channels, deep_channels = {"mobilenet_v3_small": (4, 9, 48, 576),
                                                        "efficientnet_b0": (4, 6, 112, 1280),
                                                        "efficientnet_b1": (4, 6, 112, 1280),
                                                        "efficientnet_b2": (4, 6, 120, 1408)}[name]
        early, middle, late = net.features[:cut_1], net.features[cut_1:cut_2], net.features[cut_2:]
        classifier = net.classifier
        classifier[-1] = nn.Linear(classifier[-1].in_features, len(CLASSES))

    new_head = SimpleHead(classifier) if head == "simple" else TextureHead(middle_channels, deep_channels)
    model = WasteNet(early, middle, late, new_head)

    # TO_DO 1 b) At first only the head learns. train.py unfreezes the other parts later, phase by phase.
    model.set_trainable(["head"])
    return model


def make_views(image, views):
    """The versions of one image that we show to the model. "multi": the photo, a zoom on its centre, and their mirrors."""
    if views == "full":
        return [image]
    w, h = image.size
    dx, dy = round(0.15 * w), round(0.15 * h)
    zoom = image.crop((dx, dy, w - dx, h - dy))
    return [image, ImageOps.mirror(image), zoom, ImageOps.mirror(zoom)]


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()
    device = next(model.parameters()).device

    # TO_DO 2: images -> batch -> outputs -> softmax. With several views, we average their probabilities.
    per_image = [make_views(image, model.views) for image in images]
    total = 0
    for same_view in zip(*per_image):       # one view at a time: uses less memory online
        batch = torch.stack([eval_transform(v) for v in same_view]).to(device)
        total = total + model(batch).softmax(dim=1)
    return (total / len(per_image[0])).cpu()


def heatmap(model, image, class_index):
    """Grad-CAM: which zones of the image push the model towards this class? Return a small grid between 0 and 1."""
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        middle, deep = model.features(eval_transform(image).unsqueeze(0).to(device))
    with torch.enable_grad():
        deep = deep.detach().requires_grad_(True)
        score = model.head(middle, deep)[0, class_index]
        gradient, = torch.autograd.grad(score, deep)
    weights = gradient.mean(dim=(2, 3), keepdim=True)               # how much each feature map matters for this class
    cam = (weights * deep.detach()).sum(dim=1)[0].clamp(min=0)      # weighted sum of the maps, positive part only
    return (cam / cam.max().clamp(min=1e-8)).cpu().numpy()


def save_model(model, name, path="model.pt"):
    head = "texture" if isinstance(model.head, TextureHead) else "simple"
    torch.save({"name": name, "head": head, "views": model.views, "weights": model.state_dict()}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["name"], pretrained=False, head=saved["head"])
    model.load_state_dict(saved["weights"])
    model.views = saved["views"]
    return model.eval()
