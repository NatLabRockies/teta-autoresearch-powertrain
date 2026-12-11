"""Train `train.PhysicsNet` once and cache it, so plotting does not retrain.

This mirrors `train.train_model` exactly — same seeds, same split, same
hyperparameters — but keeps the fitted weights instead of discarding them. It
imports every knob from `train` rather than copying values, so it cannot drift.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import train  # noqa: E402
from harness import train_test_split  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
CHECKPOINT = HERE / "model.pt"


def main() -> None:
    t0 = time.time()
    torch.manual_seed(train.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = train.add_features(train.load_data())
    train_df, _ = train_test_split(df, test_size=0.2, random_seed=42)

    x_tr, raw_tr = train._columns(train_df, device)
    y_tr = torch.as_tensor(
        train_df[train.TARGET].to_numpy(dtype=np.float32), device=device
    )

    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    x_tr = (x_tr - mean) / std
    y_scale = float(y_tr.std())

    model = train.PhysicsNet(len(train.NET_FEATURES)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train.LR, weight_decay=train.WEIGHT_DECAY
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train.EPOCHS
    )

    n = x_tr.shape[0]
    generator = torch.Generator(device=device).manual_seed(train.SEED)
    for epoch in range(1, train.EPOCHS + 1):
        order = torch.randperm(n, device=device, generator=generator)
        for start in range(0, n, train.BATCH):
            idx = order[start : start + train.BATCH]
            pred = model(x_tr[idx], raw_tr[idx])
            loss = torch.mean(((pred - y_tr[idx]) / y_scale) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 25 == 0 or epoch == 1:
            print(
                f"epoch {epoch}/{train.EPOCHS}  loss {loss.item():.5f}"
                f"  {time.time() - t0:.0f}s",
                flush=True,
            )
        if time.time() - t0 > train.TRAIN_SECONDS_CAP:
            print(f"time cap hit at epoch {epoch}", flush=True)
            break

    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": mean.cpu(),
            "std": std.cpu(),
            "epochs": epoch,
            "seconds": time.time() - t0,
        },
        CHECKPOINT,
    )
    print(f"saved {CHECKPOINT} after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
