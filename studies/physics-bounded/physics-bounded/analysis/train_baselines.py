"""Retrain the RouteE RF and CNN Bolt models on this project's own split.

Runs in the `routee-powertrain` pixi environment, not this project's — it needs
`routee.powertrain`, scikit-learn, torch and onnxruntime:

    cd ~/repos/routee-powertrain
    pixi run -e gpu python <this file>

The published HuggingFace models were fit by a separate pipeline on its own
data and its own split, so scoring them on this project's held-out links
compares models that have seen different training sets. This script removes
that difference: both baselines are trained on exactly the rows `train.py`
trains the physics MLP on, and nothing else.

The split is the one `harness.train_test_split` draws — a row-level mask,
seed 42, 20% held out — recomputed here rather than imported so this file has
no dependency on this project's environment. `is_test` is written alongside
the predictions, and `plots.py` asserts it matches its own mask before it
compares anything.

Inputs match the published `fe510e40` variant: speed, grade and distance,
under the same column names, so `export_baselines.py` and
`validate_baselines.py` feed the retrained models the same frames. The target
is `energy_gge` directly — the same quantity the MLP fits, so no unit
conversion — and `real_world_adjustment_factor` is 1.0, so there is nothing to
divide back out.

Hyperparameters are routee-powertrain's own defaults, except the CNN's epoch
count and batch size, which follow the settings the routee-powertrain docs
give for this dataset (`scripts/developers/cnn_training_example.py`). The
published models' metadata does not record what they were trained with.

Two things need special handling:

- **The RF is per-link**, so it can be trained on the training rows alone
  through `SklearnRandomForestTrainer.inner_train` unchanged.
- **The CNN is a sequence model**: each row's input is a five-link window of
  its own journey. A journey with 20% of its links removed at random is a
  different sequence from the one the model is asked about at prediction
  time, so training the stock `CNNTrainer` on the training rows alone would
  hand it stitched-together windows and a train/serve mismatch. Instead the
  windows are built from the unsplit frame — from features only, which is
  exactly what `train.add_features` does for the MLP's neighbour columns —
  and only the training rows contribute to the loss. `MaskedCNNTrainer`
  below does that; its training loop and ONNX export mirror `CNNTrainer`
  step for step.

Models are written to `analysis/models/{rf,cnn}` as ordinary routee model
directories, loadable with `routee.powertrain.load_model`.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import time
from datetime import date

import numpy as np
import onnxruntime as rt
import pandas as pd

import routee.powertrain as pt
from routee.powertrain.core.digest import stamp_digest
from routee.powertrain.core.metadata import Metadata
from routee.powertrain.core.model import Model
from routee.powertrain.core.model_config import ModelConfig, PredictMethod
from routee.powertrain.estimators.estimator_interface import Estimator, InputSpec
from routee.powertrain.estimators.onnx import (
    ONNX_INPUT_NAME,
    ONNXEstimator,
    _build_windows,
)
from routee.powertrain.trainers.cnn import _CNN1D, CNNTrainer
from routee.powertrain.trainers.sklearn_random_forest import (
    SklearnRandomForestTrainer,
)
from routee.powertrain.trainers.trainer import Trainer
from routee.powertrain.validation.errors import compute_errors

log = logging.getLogger(__name__)

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA_PATH = PROJECT / "data" / "processed" / "2017_Chevy_Bolt.parquet"
MODELS_DIR = HERE / "models"

#: `harness.train_test_split(df, test_size=0.2, random_seed=42)`, as a mask.
SPLIT_SEED = 42
TEST_SIZE = 0.2

TARGET = "energy_gge"
DISTANCE = "distance_mi"
TRIP = "trip_id"

CNN_EPOCHS = 200
CNN_BATCH_SIZE = 4096
RF_CORES = 16


def split_mask(n: int) -> np.ndarray:
    """True on held-out rows. Bit-identical to `harness.train_test_split`."""
    return np.random.default_rng(SPLIT_SEED).random(n) < TEST_SIZE


def load_frame() -> pd.DataFrame:
    """The dataset in `train.load_data`'s row order, with the baseline columns.

    `(journey_id, link_start_time)` is unique, so the sort is total and the
    positional split mask lands on the same rows here as in `train.py`.
    """
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["journey_id", "link_start_time"]).reset_index(drop=True)
    df["grade_pct"] = df["grade_percent"].astype(np.float32)
    df[DISTANCE] = df["miles"].astype(np.float32)
    df["speed_mph"] = df["speed_mph"].astype(np.float32)
    df[TRIP] = df["journey_id"]
    df["is_test"] = split_mask(len(df))
    return df


def model_config(architecture: str) -> ModelConfig:
    return ModelConfig(
        vehicle_description=(
            f"2017 Chevrolet Bolt | {architecture} retrained on the "
            "physics-bounded split"
        ),
        powertrain_type=pt.PowertrainType.BEV,
        feature_set=pt.FeatureSet(
            features=[
                pt.DataColumn(
                    name="speed_mph",
                    units="mph",
                    constraints=pt.Constraints(lower=0.0, upper=120.0),
                ),
                pt.DataColumn(
                    name="grade_pct",
                    units="percent",
                    constraints=pt.Constraints(lower=-30.0, upper=30.0),
                ),
                pt.DataColumn(
                    name=DISTANCE,
                    units="miles",
                    constraints=pt.Constraints(lower=0.0),
                ),
            ],
        ),
        distance=pt.DataColumn(name=DISTANCE, units="miles"),
        target=pt.TargetSet(
            targets=[pt.DataColumn(name=TARGET, units="gallons_gasoline")]
        ),
        make="chevrolet",
        model="bolt",
        year=2017,
        variant="physics-bounded-split",
        predict_method=PredictMethod.RATE,
        test_size=TEST_SIZE,
        random_seed=SPLIT_SEED,
        trip_column=TRIP,
        real_world_adjustment_factor=1.0,
    )


# ---------------------------------------------------------------------------
# A CNN trainer whose windows come from the whole frame
# ---------------------------------------------------------------------------


class MaskedCNNTrainer(CNNTrainer):
    """`CNNTrainer` with the split applied to the loss, not to the windows.

    `inner_train` receives the *unsplit* frame. Every row's lookback window is
    built from its real neighbours; `train_mask` picks the rows whose loss is
    minimised. The optimiser, schedule, gradient clipping, ONNX export and the
    export drift check are the ones in `CNNTrainer.inner_train`.
    """

    def __init__(self, train_mask: np.ndarray, **kwargs) -> None:
        super().__init__(**kwargs)
        self.train_mask = np.asarray(train_mask, dtype=bool)

    def inner_train(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame,
        config: ModelConfig,
        validation_features: pd.DataFrame | None = None,
        validation_target: pd.DataFrame | None = None,
    ) -> Estimator:
        import torch
        from torch import nn

        if len(features) != len(self.train_mask):
            raise ValueError(
                f"train_mask has {len(self.train_mask)} rows but features has "
                f"{len(features)}; pass the unsplit frame"
            )
        if self.grouping_column not in features.columns:
            raise ValueError(
                f"MaskedCNNTrainer requires a '{self.grouping_column}' column"
            )

        device = torch.device(
            self.device
            if self.device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        feature_cols = [c for c in features.columns if c != self.grouping_column]
        feature_matrix = features[feature_cols].to_numpy(dtype=np.float32)
        y_matrix = target.to_numpy(dtype=np.float32)
        if y_matrix.ndim == 1:
            y_matrix = y_matrix.reshape(-1, 1)
        n_features = len(feature_cols)
        n_targets = y_matrix.shape[1]

        # Normalisation statistics from the training rows only, as the stock
        # trainer's are from the rows it is given.
        train_features = feature_matrix[self.train_mask]
        if self.normalize_features:
            feat_mean = train_features.mean(axis=0).astype(np.float32)
            feat_std = train_features.std(axis=0).astype(np.float32)
            feat_std[feat_std < 1e-8] = 1.0
        else:
            feat_mean = np.zeros(n_features, dtype=np.float32)
            feat_std = np.ones(n_features, dtype=np.float32)

        # Windows over every row of every journey, then keep the training rows.
        windows = _build_windows(
            feature_matrix,
            features,
            self.lookback,
            self.grouping_column,
            self.pad_strategy,
        )[self.train_mask]
        X_dev = torch.from_numpy(windows).to(device)
        y_dev = torch.from_numpy(y_matrix[self.train_mask]).to(device)
        n_train = X_dev.shape[0]
        log.info("CNN training rows: %d of %d", n_train, len(features))

        torch.manual_seed(self.random_seed)
        model = _CNN1D(
            n_features=n_features,
            hidden_channels=self.hidden_channels,
            kernel_size=self.kernel_size,
            n_conv_layers=self.n_conv_layers,
            n_targets=n_targets,
            feat_mean=feat_mean,
            feat_std=feat_std,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        steps_per_epoch = max(1, (n_train + self.batch_size - 1) // self.batch_size)
        warmup_steps = self.warmup_epochs * steps_per_epoch
        cosine_epochs = max(1, self.epochs - self.warmup_epochs)
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, cosine_epochs * steps_per_epoch),
            eta_min=self.min_learning_rate,
        )
        if warmup_steps > 0:
            scheduler: torch.optim.lr_scheduler.LRScheduler = (
                torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[
                        torch.optim.lr_scheduler.LinearLR(
                            optimizer, start_factor=1e-8, total_iters=warmup_steps
                        ),
                        cosine_scheduler,
                    ],
                    milestones=[warmup_steps],
                )
            )
        else:
            scheduler = cosine_scheduler
        loss_fn = nn.MSELoss()
        model.train()
        log.info(
            "CNN training: device=%s epochs=%d batches/epoch=%d hidden=%d conv_layers=%d",
            device.type,
            self.epochs,
            steps_per_epoch,
            self.hidden_channels,
            self.n_conv_layers,
        )
        rng = np.random.default_rng(self.random_seed)
        for epoch_idx in range(self.epochs):
            epoch_start = time.time()
            perm = torch.from_numpy(rng.permutation(n_train)).to(device)
            loss_accum = torch.zeros((), device=device)
            n_batches = 0
            for s in range(0, n_train, self.batch_size):
                b = perm[s : s + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(model(X_dev[b]), y_dev[b])
                loss.backward()
                if self.grad_clip_norm is not None and self.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=self.grad_clip_norm
                    )
                optimizer.step()
                scheduler.step()
                loss_accum += loss.detach()
                n_batches += 1
            if (epoch_idx + 1) % 10 == 0 or epoch_idx == 0:
                log.info(
                    "  epoch %d/%d  loss=%.6f  lr=%.2e  elapsed=%.1fs",
                    epoch_idx + 1,
                    self.epochs,
                    (loss_accum / max(1, n_batches)).item(),
                    optimizer.param_groups[0]["lr"],
                    time.time() - epoch_start,
                )

        for p in model.parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError("CNN training produced non-finite parameters")

        model.eval()
        model = model.to("cpu")

        # Two differences from `CNNTrainer.inner_train`, both because torch
        # 2.6 (the `gpu` environment) exports a fixed batch of one from the
        # stock call: `torch.export` specialises a dimension whose example
        # size is 1, so the example batch is 2; and the keyed `dynamic_shapes`
        # form is matched against `input_names` rather than the forward's
        # parameter name, so the positional form is used.
        dummy = torch.zeros(2, self.lookback, n_features, dtype=torch.float32)
        onnx_program = torch.onnx.export(
            model,
            (dummy,),
            input_names=[ONNX_INPUT_NAME],
            output_names=["output"],
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            opset_version=18,
            dynamo=True,
        )
        assert onnx_program is not None
        onnx_proto = onnx_program.model_proto

        sanity_x = np.random.default_rng(self.random_seed).standard_normal(
            (4, self.lookback, n_features)
        ).astype(np.float32)
        with torch.no_grad():
            torch_out = model(torch.from_numpy(sanity_x)).cpu().numpy()
        onnx_out = rt.InferenceSession(
            onnx_proto.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, {ONNX_INPUT_NAME: sanity_x})[0]
        if not np.allclose(onnx_out, torch_out, rtol=1e-3, atol=1e-4):
            raise RuntimeError(
                "ONNX export drift exceeded tolerance: "
                f"max|Δ|={float(np.max(np.abs(torch_out - onnx_out))):.2e}"
            )

        return ONNXEstimator(
            onnx_proto,
            input_spec=InputSpec(
                lookback=self.lookback,
                grouping_column=self.grouping_column,
                pad_strategy=self.pad_strategy,
            ),
        )


# ---------------------------------------------------------------------------
# `Trainer.train`, with the split supplied rather than drawn
# ---------------------------------------------------------------------------


def fit_on_split(
    trainer: Trainer,
    df: pd.DataFrame,
    config: ModelConfig,
    *,
    context_from_all_rows: bool,
) -> Model:
    """Everything `Trainer.train` does, except drawing its own split.

    `df` carries `is_test`. With `context_from_all_rows` the trainer is handed
    the whole frame and is trusted to apply the mask itself (the CNN); without
    it, only the training rows (the RF). Metadata errors are computed on the
    held-out rows either way — note that for the CNN, `compute_errors` windows
    the held-out rows on their own, so the numbers stamped into its metadata
    come from stitched windows. The comparison in `plots.py` does not use
    them: it scores the full frame through `export_baselines.py`.
    """
    df = df.copy()
    rate_name = f"{TARGET}_rate"
    df[rate_name] = df[TARGET] / df[config.distance.name]

    train = df if context_from_all_rows else df[~df["is_test"]]
    test = df[df["is_test"]]

    name_list = list(config.feature_set.feature_name_list)
    for extra in trainer.required_extra_columns:
        if extra not in name_list:
            name_list.append(extra)
    features = train[name_list]
    if features.isnull().values.any():
        raise ValueError("Features contain null values")
    target = train[[rate_name]]

    estimator = trainer.inner_train(features=features, target=target, config=config)
    estimator.bind_io_contract(config)

    errors = compute_errors(test, estimator, config)
    metadata = Metadata.from_config(
        config,
        errors=errors,
        estimator_type=estimator.__class__.__name__,
        model_file="model" + estimator.file_extension,
        architecture_tag=trainer.architecture_tag,
        input_spec=estimator.input_spec.model_dump(mode="json"),
        trained_date=date.today().isoformat(),
    )
    stamp_digest(metadata, estimator.to_bytes())
    return Model(estimator, metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only", choices=["rf", "cnn"], help="train one model instead of both"
    )
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    parser.add_argument("--out", type=pathlib.Path, default=MODELS_DIR)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )

    df = load_frame()
    n_test = int(df["is_test"].sum())
    log.info(
        "rows %d  journeys %d  training %d  held out %d",
        len(df),
        df["journey_id"].nunique(),
        len(df) - n_test,
        n_test,
    )
    args.out.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "rf"):
        t0 = time.time()
        rf = fit_on_split(
            SklearnRandomForestTrainer(cores=RF_CORES),
            df,
            model_config("random forest"),
            context_from_all_rows=False,
        )
        log.info("rf trained in %.0fs\n%s", time.time() - t0, rf.metadata.errors)
        rf.to_file(args.out / "rf")
        log.info("wrote %s", args.out / "rf")

    if args.only in (None, "cnn"):
        t0 = time.time()
        cnn = fit_on_split(
            MaskedCNNTrainer(
                train_mask=~df["is_test"].to_numpy(),
                grouping_column=TRIP,
                epochs=args.epochs,
                batch_size=CNN_BATCH_SIZE,
            ),
            df,
            model_config("cnn"),
            context_from_all_rows=True,
        )
        log.info("cnn trained in %.0fs\n%s", time.time() - t0, cnn.metadata.errors)
        cnn.to_file(args.out / "cnn")
        log.info("wrote %s", args.out / "cnn")


if __name__ == "__main__":
    main()
