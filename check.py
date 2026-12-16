"""Check your TO_DOs in a few seconds.    Run: python check.py"""
import subprocess

import torch
from PIL import Image
from torch import nn

import model as m
import train as t


def outputs_ok():
    for name in m.MODELS:
        net = m.build_model(name, pretrained=False).eval()
        shape = tuple(net(torch.zeros(2, 3, 224, 224)).shape)
        assert shape == (2, 5), f"{name} should give (2, 5), it gives {shape}"
        assert any(p.requires_grad for p in net.parameters()), f"{name}: every layer is frozen, nothing can learn"


def probabilities_ok():
    p = m.predict(m.build_model(t.MODEL, pretrained=False), [Image.new("RGB", (300, 200), c) for c in ("red", "blue", "white")])
    assert tuple(p.shape) == (3, 5), f"3 images should give (3, 5), you return {tuple(p.shape)}"
    assert p.min() >= 0 and torch.allclose(p.sum(dim=1), torch.ones(3), atol=1e-4), "each row must sum to 1: which function does that?"


class Toy(torch.utils.data.Dataset):
    """20 easy examples: the class is written in the input."""
    def __len__(self): return 20
    def __getitem__(self, i): return nn.functional.one_hot(torch.tensor(i % 5), 5).float(), i % 5


class AlwaysCardboard(nn.Module):
    def forward(self, x): return torch.tensor([1.0, 0, 0, 0, 0], device=x.device).repeat(len(x), 1)


toy = torch.utils.data.DataLoader(Toy(), 6)


def training_ok():
    torch.manual_seed(0)
    net = nn.Linear(5, 5).to(t.DEVICE)
    opt = torch.optim.SGD(net.parameters(), lr=0.5)
    losses = [t.train_one_epoch(net, toy, opt, nn.CrossEntropyLoss()) for _ in range(15)]
    assert losses[-1] < 0.5 * losses[0], "the loss does not go down: are the 5 steps there, in the right order?"


def accuracy_ok():
    got = t.evaluate(nn.Identity(), toy)
    assert abs(got - 1) < 1e-6, f"a perfect model should get 1.0, you return {got}"
    got = t.evaluate(AlwaysCardboard(), toy)
    assert abs(got - 0.2) < 1e-6, f"a model that always says 'cardboard' should get 0.2 here, you return {got}"


def secrets_ok():
    r = subprocess.run(["git", "ls-files", ".env", ".streamlit/secrets.toml"], capture_output=True, text=True)
    assert not r.stdout.strip(), "your secrets are followed by git! Run: git rm --cached .env   then ask for a new token"


for title, test in [("TO_DO 1  model", outputs_ok), ("TO_DO 2  probabilities", probabilities_ok), ("TO_DO 3  training step", training_ok),
                    ("TO_DO 4  accuracy", accuracy_ok), ("Secrets are not in git", secrets_ok)]:
    try:
        test()
        print(f"OK       {title}")
    except NotImplementedError:
        print(f"to do    {title}")
    except Exception as e:
        print(f"PROBLEM  {title}: {e}")
