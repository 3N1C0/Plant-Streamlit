"""Train the three models from the notebook and SAVE THEIR WEIGHTS to dashboard/models/.

Run this once after ImagePreprocessing.ipynb has created data/project_train.npz
and data/project_test.npz:

    python dashboard/train_models.py

Same settings as Project-Proposal-Final.ipynb. Results can differ a little from the
notebook because CPU and GPU runs are not bit-for-bit identical.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_defs import DATA_DIR, MODEL_BUILDERS, MODEL_DIR  # noqa: E402


def to_tensor(images):
    return torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) / 255


def train_model(model, train_data, X_train, y_train, X_valid, y_valid, n_epochs):
    """Notebook cell 31 (MLP and CNN)."""
    torch.manual_seed(42)
    loader = DataLoader(train_data, batch_size=32, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_acc, valid_acc = [], []
    for epoch in range(n_epochs):
        model.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tr = (model(X_train).argmax(dim=1) == y_train).float().mean().item()
            va = (model(X_valid).argmax(dim=1) == y_valid).float().mean().item()
        train_acc.append(tr)
        valid_acc.append(va)
        print(f"  epoch {epoch + 1}: train {tr:.3f}  valid {va:.3f}")
    return train_acc, valid_acc


def train_dropout(model, train_data, X_train, y_train, X_valid, y_valid):
    """Notebook cell 43 (dropout CNN with early stopping, patience 10, max 25 epochs)."""
    torch.manual_seed(42)
    loader = DataLoader(train_data, batch_size=32, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_acc, best_epoch, best_weights, no_improve = 0, None, None, 0
    train_acc, valid_acc = [], []
    for epoch in range(25):
        model.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss_fn(model(X_batch), y_batch).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tr = (model(X_train).argmax(dim=1) == y_train).float().mean().item()
            va = (model(X_valid).argmax(dim=1) == y_valid).float().mean().item()
        train_acc.append(tr)
        valid_acc.append(va)
        if va > best_acc:
            best_acc, best_epoch = va, epoch + 1
            best_weights = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        print(f"  epoch {epoch + 1}: train {tr:.3f}  valid {va:.3f}")
        if no_improve == 10:
            print(f"  stopped after epoch {epoch + 1}")
            break
    model.load_state_dict(best_weights)
    return train_acc, valid_acc, best_epoch, best_acc


def main():
    train = np.load(DATA_DIR / "project_train.npz")  # holds train and valid splits
    test = np.load(DATA_DIR / "project_test.npz")

    X_train, y_train = to_tensor(train["train_images"]), torch.tensor(train["train_labels"])
    X_valid, y_valid = to_tensor(train["valid_images"]), torch.tensor(train["valid_labels"])
    X_test, y_test = to_tensor(test["test_images"]), torch.tensor(test["test_labels"])
    class_names = [str(c) for c in train["class_names"]]
    train_data = TensorDataset(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 1) MLP, 15 epochs
    print("MLP")
    torch.manual_seed(42)
    mlp = MODEL_BUILDERS["mlp"]()
    tr, va = train_model(mlp, train_data, X_train, y_train, X_valid, y_valid, 15)
    summary["mlp"] = {"train": tr, "valid": va}

    # 2) CNN without dropout, 15 epochs
    print("CNN (no dropout)")
    torch.manual_seed(42)
    cnn = MODEL_BUILDERS["cnn"]()
    tr, va = train_model(cnn, train_data, X_train, y_train, X_valid, y_valid, 15)
    summary["cnn"] = {"train": tr, "valid": va}

    # 3) CNN with dropout, early stopping
    print("CNN with dropout")
    torch.manual_seed(42)
    dropout_cnn = MODEL_BUILDERS["cnn_dropout"]()
    tr, va, best_epoch, best_acc = train_dropout(dropout_cnn, train_data, X_train, y_train, X_valid, y_valid)
    summary["cnn_dropout"] = {"train": tr, "valid": va, "best_epoch": best_epoch, "best_valid": best_acc}

    # Save the weights (state_dict) - this is the file the dashboard loads
    for name, model in [("mlp", mlp), ("cnn", cnn), ("cnn_dropout", dropout_cnn)]:
        model.eval()
        torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")
        print(f"saved {MODEL_DIR / (name + '.pt')}")

    # Test-set accuracy for every model, so the dashboard can show all three
    with torch.no_grad():
        for name, model in [("mlp", mlp), ("cnn", cnn), ("cnn_dropout", dropout_cnn)]:
            acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
            summary[name]["test_accuracy"] = acc
            print(f"{name} test accuracy: {acc:.4f}")

    with open(MODEL_DIR / "training_summary.json", "w") as f:
        json.dump({"class_names": class_names, **summary}, f, indent=1)
    print("done")


if __name__ == "__main__":
    main()
