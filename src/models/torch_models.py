"""Retele neuronale in PyTorch pentru predictia celor 24 de preturi ale zilei urmatoare."""

import torch
from torch import nn


class MLP(nn.Module):
    """Perceptron multistrat cu iesire multipla (cele 24 de ore odata).

    Intrari: vectorul zilnic din `build_daily_dataset` (preturi D-1, D-2, D-7,
    exogene D si D-1, ziua saptamanii).
    """

    def __init__(self, n_inputs: int, hidden: tuple[int, ...] = (314,), dropout: float = 0.161, n_outputs: int = 24):
        super().__init__()
        layers: list[nn.Module] = []
        previous = n_inputs
        for size in hidden:
            layers += [nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)]
            previous = size
        layers.append(nn.Linear(previous, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LSTMForecaster(nn.Module):
    """LSTM care citeste ultimele ore (pret + exogene) si prezice ziua urmatoare.

    - `sequence`: (batch, ore_trecute, variabile_pe_ora), de ex. 168 ore x 3 variabile;
    - `static`: (batch, n_static), prognozele exogene pentru ziua D + ziua saptamanii.
    Starea finala a LSTM-ului se concateneaza cu `static` si trece printr-un strat dens.
    """

    def __init__(
        self,
        n_step_features: int,
        n_static: int,
        hidden: int = 222,
        num_layers: int = 3,
        dropout: float = 0.181,
        n_outputs: int = 24,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_step_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_outputs),
        )

    def forward(self, sequence: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, (hidden_state, _) = self.lstm(sequence)
        return self.head(torch.cat([hidden_state[-1], static], dim=1))
