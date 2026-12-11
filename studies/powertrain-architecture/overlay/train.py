"""Starting model: the physics-bounded MLP from bev-physics-study.

A physics formula prices each link. The network only sets dials inside it,
each squashed into an interval derived from the vehicle's FASTSim constants,
so the physics checks hold for any weights. This is the `pbl` variant of
bev-aug31/analysis/compass (one link of lookback, load-dependent efficiency),
generalized from the 2017 Bolt to any powertrain in `vehicles.toml`:

    rate = cruise + climb - descent + speed_up - braking     (GGE per mile)

- cruise:   flat-road rate, between road load at the best efficiency and road
            load at the worst plus accessories (and, for an HEV, the fuel its
            engine may burn charging the battery).
- climb:    at least the potential energy, at most that over the worst
            efficiency plus the cruise's unused headroom.
- descent:  the road load gravity now carries (with the losses the cruise was
            paying on it), plus regen of the rest at the vehicle's regen
            efficiency, which is 0 for a conventional. A conventional's descent
            always keeps its accessory fuel: its engine never stops.
- speed_up: charge for accelerations hidden in the link, fading with length.
- braking:  regen of the kinetic energy released entering the link faster
            than it is driven; 0 without regen.

The network never sees the link's own grade or length, so grade and length
act only through the formula. Feeding it anything that tracks them (for
instance prev_grade_percent or prev_miles, which equal the link's own values
mid-route) reopens what the structure closes: see domain.md.
"""

import math
import time

import numpy as np
import torch
from torch import nn

import contract
import harness
from validator import physics

MODEL_FAMILY = "PhysicsBoundedMLP"

# What the network sees. Grade and length enter only through the formula.
FEATURES = [
    "speed_mph",
    "prev_speed_mph",
    "sinuosity",
    "turn_degrees",
    "prev_sinuosity",
    "has_prev",
]
# What the formula reads, in physical units.
RAW = ["speed_mph", "grade_percent", "miles", "prev_speed_mph"]

HIDDEN = 128
BATCH_SIZE = 8192
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 300
TRAIN_SHARE_OF_BUDGET = 0.8
SEED = 0
ONNX_OPSET = 17

LENGTH_SCALE_MI = 0.05
GRADE_SLACK_REF = 1.0
MIN_MS = 1e-3
# Keeps a length scale off zero: softplus underflows for a very negative head,
# and -miles / 0 has a NaN gradient even though its exp is a clean 0.
MIN_SCALE = 1e-3
#: Share of the loss weighted by link length (1: the loss follows energy).
LENGTH_WEIGHT = 1.0


def _softplus(x: torch.Tensor) -> torch.Tensor:
    """softplus, spelled out: onnxruntime has no float64 Softplus kernel."""
    return torch.log(1.0 + torch.exp(-torch.abs(x))) + torch.clamp(x, min=0.0)


class Model(nn.Module):
    columns: torch.Tensor
    raw_columns: torch.Tensor
    mu: torch.Tensor
    sd: torch.Tensor

    def __init__(
        self, vehicle: physics.Vehicle, mean: np.ndarray, std: np.ndarray
    ) -> None:
        super().__init__()
        v = vehicle
        self.register_buffer("columns", torch.tensor(contract.column_indices(FEATURES)))
        self.register_buffer("raw_columns", torch.tensor(contract.column_indices(RAW)))
        # One extra network input: kinetic energy gained entering the link.
        self.register_buffer("mu", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(std, dtype=torch.float32))
        self.body = nn.Sequential(
            nn.Linear(len(FEATURES) + 1, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
        )
        # cruise, climb loss, gentle descent, speed-up, braking, speed-up
        # growth and its length scale, braking growth and its length scale,
        # steep descent.
        bias = [0.0, 0.0, 0.0, -3.0, -3.0, -3.0, 0.0, -3.0, 0.0, 0.0]
        self.head = nn.Linear(HIDDEN, len(bias))
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.copy_(torch.tensor(bias))

        # Vehicle constants, baked into the graph as float64 scalars.
        self.mass = v.mass_kg
        self.eff_mass = v.effective_mass_kg
        self.crr = v.rr_coef
        self.cda = v.cda_m2
        self.eta_min = v.eta_drive_min
        self.eta_max = v.eta_drive_max
        self.eta_regen = v.eta_regen_max
        self.k_pot = v.mass_kg * physics.G * physics.MI_TO_M / 100.0 / physics.J_PER_GGE
        self.allowance_watts = (
            physics.ACCESSORY_MULTIPLE * v.aux_source_watts
            + physics.ACCESSORY_EXTRA_WATTS
            + v.charge_fuel_watts
        )
        # Fuel a conventional burns whatever the road does (half of it, as
        # the checker's floor), per second.
        self.idle_watts = (
            physics.FLOOR_SAFETY_FACTOR * v.aux_source_watts
            if v.engine_always_on
            else 0.0
        )

    def kinetic(self, speed_mph: torch.Tensor) -> torch.Tensor:
        vel = speed_mph * physics.MPH_TO_MS
        return 0.5 * self.eff_mass * vel**2 / physics.J_PER_GGE

    def net_inputs(self, x: torch.Tensor) -> torch.Tensor:
        selected = torch.index_select(x, 1, self.columns)
        raw = torch.index_select(x, 1, self.raw_columns).double()
        entry = (self.kinetic(raw[:, 0]) - self.kinetic(raw[:, 3])).float()
        return torch.cat([selected, entry.unsqueeze(-1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        heads = self.head(self.body((self.net_inputs(x) - self.mu) / self.sd))
        a, b, c, t, u, w, lam, w2, lam2, steep = heads.double().unbind(dim=-1)
        raw = torch.index_select(x, 1, self.raw_columns).double()
        speed, grade, miles, prev = raw.unbind(dim=-1)

        vel = speed * physics.MPH_TO_MS
        per_mile_s = physics.MI_TO_M / torch.clamp(vel, min=MIN_MS)
        resistance = (
            (
                self.crr * self.mass * physics.G
                + 0.5 * physics.AIR_DENSITY * self.cda * vel**2
            )
            * physics.MI_TO_M
            / physics.J_PER_GGE
        )
        allowance = self.allowance_watts * per_mile_s / physics.J_PER_GGE
        idle = self.idle_watts * per_mile_s / physics.J_PER_GGE
        transient = physics.TRANSIENT_KINETIC_MULTIPLE * self.kinetic(speed)

        floor = resistance / self.eta_max + idle
        ceiling = resistance / self.eta_min + allowance
        cruise = floor + (ceiling - floor) * torch.sigmoid(a)

        up = torch.clamp(grade, min=0.0)
        down = torch.clamp(-grade, min=0.0)
        slack = (ceiling - cruise) * torch.clamp(up / GRADE_SLACK_REF, max=1.0)
        climb = self.k_pot * up + torch.sigmoid(b) * (
            self.k_pot * up * (1.0 / self.eta_min - 1.0) + slack
        )

        potential = self.k_pot * down
        carried = torch.minimum(potential, resistance)
        shed = torch.minimum(
            torch.clamp(cruise - resistance, min=0.0),
            resistance * (1.0 / self.eta_min - 1.0),
        )
        descent = torch.sigmoid(c) * carried * (
            1.0 + shed / resistance
        ) + torch.sigmoid(steep) * self.eta_regen * (potential - carried)
        # Never below the fuel an always-on engine burns anyway.
        descent = torch.minimum(descent, torch.clamp(cruise - idle, min=0.0))

        growth = torch.sigmoid(w) * torch.exp(
            -miles / (LENGTH_SCALE_MI * (_softplus(lam) + MIN_SCALE))
        )
        speed_up = (
            (transient / self.eta_max) * torch.sigmoid(t) * (1.0 - growth) / miles
        )

        released = torch.where(prev > speed, self.kinetic(prev), torch.zeros_like(prev))
        cap = self.eta_regen * torch.maximum(transient, self.kinetic(prev))
        braking = torch.sigmoid(u) * torch.minimum(released, cap)
        braking = braking * (
            1.0
            - torch.sigmoid(w2)
            * torch.exp(-miles / (LENGTH_SCALE_MI * (_softplus(lam2) + MIN_SCALE)))
        )
        rate = cruise + climb - descent + speed_up - braking / miles
        return rate.float()


def train_one(dataset_id: str) -> None:
    """Fit on one dataset and leave the model at `harness.model_path(dataset_id)`."""
    started = time.monotonic()
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vehicle = physics.load_vehicle(dataset_id)

    train_df = contract.load_train(dataset_id)
    x = contract.build_inputs(train_df)
    y = train_df[contract.TARGET].to_numpy(dtype=np.float32)

    width = len(FEATURES) + 1
    probe = Model(vehicle, np.zeros(width), np.ones(width))
    with torch.no_grad():
        net_x = probe.net_inputs(torch.from_numpy(x)).numpy()
    std = net_x.std(axis=0)
    model = Model(vehicle, net_x.mean(axis=0), np.where(std > 0, std, 1.0)).to(device)

    miles = x[:, contract.INPUT_COLUMNS.index("miles")]
    weight = (1.0 - LENGTH_WEIGHT) + LENGTH_WEIGHT * miles / miles.mean()
    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)
    w_t = torch.from_numpy(weight.astype(np.float32)).to(device)
    y_scale = float(y.std())

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    budget = TRAIN_SHARE_OF_BUDGET * harness.TIME_BUDGET_SECONDS
    model.train()
    for _ in range(MAX_EPOCHS):
        spent = time.monotonic() - started
        if spent > budget:
            break
        # Cosine decay over the time budget rather than a fixed epoch count.
        for group in optimizer.param_groups:
            group["lr"] = (
                LEARNING_RATE * 0.5 * (1.0 + math.cos(math.pi * spent / budget))
            )
        order = torch.randperm(len(x_t), device=device)
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            err = (model(x_t[batch]) - y_t[batch]) / y_scale
            loss = torch.mean(w_t[batch] * err**2)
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
    harness.run(train_one, model_family=MODEL_FAMILY, features=FEATURES + RAW)
