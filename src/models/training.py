"""Bucla de antrenare comuna pentru retelele PyTorch, cu oprire timpurie."""

import copy
import random
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tensors(arrays: tuple[np.ndarray, ...]) -> list[torch.Tensor]:
    return [torch.as_tensor(a, dtype=torch.float32) for a in arrays]


def train_model(
    model: nn.Module,
    train_inputs: tuple[np.ndarray, ...],
    y_train: np.ndarray,
    val_inputs: tuple[np.ndarray, ...],
    y_val: np.ndarray,
    epochs: int = 300,
    lr: float = 1e-3,
    batch_size: int = 32,
    patience: int = 30,
    weight_decay: float = 1e-5,
    verbose: bool = True,
    on_epoch_end: Callable[[int, float], None] | None = None,
) -> tuple[nn.Module, list[dict]]:
    """Antreneaza cu Adam + MAE (L1) si pastreaza epoca cu cea mai mica eroare pe validare.

    `train_inputs` e un tuplu, ca sa mearga si pentru modele cu mai multe intrari
    (LSTM primeste secventa + variabilele statice).
    `on_epoch_end(epoch, val_loss)` e apelat dupa fiecare epoca; Optuna il
    foloseste ca sa opreasca devreme incercarile slabe (pruning).
    """
    device = get_device()
    model.to(device)

    train_loader = DataLoader(TensorDataset(*_tensors(train_inputs), *_tensors((y_train,))), batch_size=batch_size, shuffle=True)
    val_tensors = [t.to(device) for t in _tensors(val_inputs)]
    y_val_tensor = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.L1Loss()  # MAE: metrica principala in predictia pretului energiei

    best_state, best_val, epochs_without_improvement = None, float("inf"), 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for *inputs, target in train_loader:
            inputs = [t.to(device) for t in inputs]
            target = target.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(*inputs), target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(target)
        train_loss /= len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(*val_tensors), y_val_tensor).item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val, best_state, epochs_without_improvement = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            epochs_without_improvement += 1

        if on_epoch_end is not None:
            on_epoch_end(epoch, val_loss)
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"epoca {epoch:4d}  train={train_loss:.4f}  val={val_loss:.4f}  (cel mai bun val={best_val:.4f})")
        if epochs_without_improvement >= patience:
            if verbose:
                print(f"Oprire timpurie la epoca {epoch}: validarea nu s-a mai imbunatatit de {patience} epoci.")
            break

    model.load_state_dict(best_state)
    return model, history


def predict(model: nn.Module, inputs: tuple[np.ndarray, ...]) -> np.ndarray:
    device = get_device()
    model.to(device).eval()
    with torch.no_grad():
        output = model(*[t.to(device) for t in _tensors(inputs)])
    return output.cpu().numpy()
