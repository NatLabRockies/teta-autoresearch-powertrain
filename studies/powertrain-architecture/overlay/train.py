import time

import numpy as np
import torch
from torch import nn

import contract
import harness

# --- shared defaults ---
# A coarse label for the kind of model below — "RandomForest", "MLP", "CNN",
# "GRU", "Linear". Free text, recorded with every result so experiments can be
# grouped by family afterwards. Keep it matched to what `build_model` returns.
MODEL_FAMILY = "MLP"

# The contract inputs this model uses (see `contract.INPUT_COLUMNS`). The ONNX
# graph always takes all of them; the selection happens inside the graph.
FEATURES = ["speed_mph", "grade_percent"]

HIDDEN = 64
LAYERS = 2
BATCH_SIZE = 8192
LEARNING_RATE = 1e-3
MAX_EPOCHS = 20
# Stop starting epochs once this share of the time budget is spent, leaving
# room to export before the harness kills the run.
TRAIN_SHARE_OF_BUDGET = 0.8
SEED = 0

ONNX_OPSET = 17


class Model(nn.Module):
    """Selects the features, standardizes them, and maps them to a rate."""

    columns: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        super().__init__()
        self.register_buffer(
            "columns", torch.tensor(contract.column_indices(FEATURES), dtype=torch.long)
        )
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        layers: list[nn.Module] = []
        width = len(FEATURES)
        for _ in range(LAYERS):
            layers += [nn.Linear(width, HIDDEN), nn.ReLU()]
            width = HIDDEN
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        selected = torch.index_select(x, 1, self.columns)
        return self.net((selected - self.mean) / self.std).squeeze(-1)


def train_one(dataset_id: str) -> None:
    """Fit a model on one dataset and leave it at `harness.model_path(dataset_id)`.

    Called once per dataset in the session. Scoring is not done here: the
    harness hands the saved model to the validator.
    """
    started = time.monotonic()
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = contract.load_train(dataset_id)
    x = contract.build_inputs(train_df)
    y = train_df[contract.TARGET].to_numpy(dtype=np.float32)
    selected = x[:, contract.column_indices(FEATURES)]
    std = selected.std(axis=0)
    model = Model(selected.mean(axis=0), np.where(std > 0, std, 1.0)).to(device)

    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    deadline = started + TRAIN_SHARE_OF_BUDGET * harness.TIME_BUDGET_SECONDS

    model.train()
    for _ in range(MAX_EPOCHS):
        if time.monotonic() > deadline:
            break
        order = torch.randperm(len(x_t), device=device)
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x_t[batch]), y_t[batch])
            loss.backward()
            optimizer.step()

    model.eval().cpu()
    torch.onnx.export(
        model,
        (torch.zeros(1, len(contract.INPUT_COLUMNS)),),
        harness.model_path(dataset_id),
        input_names=["links"],
        output_names=["energy_rate"],
        dynamic_axes={"links": {0: "n"}, "energy_rate": {0: "n"}},
        opset_version=ONNX_OPSET,
        dynamo=False,
    )


if __name__ == "__main__":
    harness.run(train_one, model_family=MODEL_FAMILY, features=FEATURES)
