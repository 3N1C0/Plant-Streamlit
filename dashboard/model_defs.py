"""Model architectures copied from Project-Proposal-Final.ipynb, plus loaders.

Keep these identical to the notebook cells, or saved weights will not load.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"
DATA_DIR = HERE.parent / "data"
IMG = 64
N_CLASSES = 38


def make_mlp():
    # notebook cell 34
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * IMG * IMG, 512),
        nn.ReLU(),
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Linear(128, N_CLASSES),
    )


def make_cnn():
    # notebook cell 39 (no dropout)
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 16 * 16, N_CLASSES),
    )


def make_cnn_dropout():
    # notebook cell 43 (dropout before the final layer)
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Dropout(p=0.5),
        nn.Linear(64 * 16 * 16, N_CLASSES),
    )


MODEL_BUILDERS = {
    "mlp": make_mlp,
    "cnn": make_cnn,
    "cnn_dropout": make_cnn_dropout,
}
MODEL_LABELS = {
    "mlp": "MLP",
    "cnn": "CNN (no dropout)",
    "cnn_dropout": "CNN with dropout",
}


def weights_path(name):
    return MODEL_DIR / f"{name}.pt"


def models_ready():
    return all(weights_path(n).exists() for n in MODEL_BUILDERS)


def load_models():
    """Return {name: model} in eval mode. Raises FileNotFoundError if weights are missing."""
    loaded = {}
    for name, build in MODEL_BUILDERS.items():
        path = weights_path(name)
        if not path.exists():
            raise FileNotFoundError(path)
        model = build()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        loaded[name] = model
    return loaded


def preprocess(pil_image):
    """Same steps as the data prep: RGB, 64x64, pixels 0 to 1, (1, 3, 64, 64)."""
    img = pil_image.convert("RGB").resize((IMG, IMG))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.tensor(arr).permute(2, 0, 1).unsqueeze(0)


def class_names():
    """The 38 class names, in the same order the models were trained on (sorted folder names)."""
    import json

    with open(HERE / "data" / "notebook_results.json") as f:
        return json.load(f)["class_names"]
