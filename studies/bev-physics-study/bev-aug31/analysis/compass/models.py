"""The three models. Each takes a frame of links in journey order and returns GGE/mi.

- `RandomForest`: routee-powertrain's `SklearnRandomForestTrainer` defaults
  (20 trees, depth 10, min split 10) predicting the rate from speed and grade.
  Length only multiplies the rate into link energy. Stateless.
- `DomainGuidedMLP`: the US-RSE domain-guided session's final model (e315384):
  two 11 -> 128 -> 128 -> 1 MLPs, averaged, predicting the rate directly.
- `PhysicsBoundedMLP`: the physics-bounded session's structured model
  (bev-aug31/train.py at 2b5c37e) with its inputs cut to one link of
  lookback. The one structural change that forces: the regen term was gated on
  the kinetic energy released between the previous and *next* link; with no
  next link it is gated on the energy released entering this one,
  max(ke(prev) - ke(speed), 0). That is zero whenever the link is entered no
  faster than it is driven, which includes every link in the physics sweep, so
  the guarantees are unchanged.
"""

from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

import common as C
import physics_checks
from common import physics

# ---------------------------------------------------------------------------
# Random forest
# ---------------------------------------------------------------------------


class RandomForest:
    key = "rf"

    def __init__(self, model=None) -> None:
        self.model = model

    def fit(self, df: pd.DataFrame) -> "RandomForest":
        from sklearn.ensemble import RandomForestRegressor

        self.model = RandomForestRegressor(
            n_estimators=20,
            max_depth=10,
            min_samples_split=10,
            n_jobs=-1,
            random_state=0,
        ).fit(C.rf_features(df), df[C.TARGET].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(C.rf_features(df)).astype(np.float64)

    def save(self) -> None:
        with open(C.MODELS_DIR / "rf.pkl", "wb") as fh:
            pickle.dump(self.model, fh)

    @classmethod
    def load(cls) -> "RandomForest":
        with open(C.MODELS_DIR / "rf.pkl", "rb") as fh:
            return cls(pickle.load(fh))

    def to_onnx(self) -> bytes:
        from skl2onnx import to_onnx

        x = np.zeros((1, len(C.RF_FEATURES)), dtype=np.float32)
        return to_onnx(self.model, x, target_opset=17).SerializeToString()


# ---------------------------------------------------------------------------
# Shared MLP training loop
# ---------------------------------------------------------------------------

BATCH = 8192
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN = 128


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _train(
    net: nn.Module,
    inputs: tuple[Tensor, ...],
    y: Tensor,
    epochs: int,
    seed: int,
    loss_fn,
) -> None:
    generator = torch.Generator(device=y.device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = y.shape[0]
    t0 = time.time()
    for epoch in range(epochs):
        order = torch.randperm(n, device=y.device, generator=generator)
        for start in range(0, n, BATCH):
            idx = order[start : start + BATCH]
            loss = loss_fn(net(*(t[idx] for t in inputs)), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 50 == 0:
            print(
                f"    epoch {epoch + 1}/{epochs}  {time.time() - t0:.0f}s", flush=True
            )
    net.eval()


# ---------------------------------------------------------------------------
# Domain-guided MLP
# ---------------------------------------------------------------------------


class _DGNet(nn.Module):
    """Two members averaged, with the standardization folded in."""

    def __init__(self, n_features: int, n_members: int = 2) -> None:
        super().__init__()
        self.members = nn.ModuleList(
            nn.Sequential(
                nn.Linear(n_features, HIDDEN),
                nn.ReLU(),
                nn.Linear(HIDDEN, HIDDEN),
                nn.ReLU(),
                nn.Linear(HIDDEN, 1),
            )
            for _ in range(n_members)
        )
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sd", torch.ones(n_features))
        self.register_buffer("y_mu", torch.zeros(()))
        self.register_buffer("y_sd", torch.ones(()))

    def forward(self, x: Tensor) -> Tensor:
        z = (x - self.mu) / self.sd
        out = torch.stack([m(z).squeeze(-1) for m in self.members]).mean(dim=0)
        return out * self.y_sd + self.y_mu


class DomainGuidedMLP:
    key = "dg"
    EPOCHS = 320
    SEED = 52

    def __init__(self, net: _DGNet | None = None) -> None:
        self.net = net

    def fit(self, df: pd.DataFrame) -> "DomainGuidedMLP":
        device = _device()
        x = C.dg_features(df)
        y = df[C.TARGET].to_numpy()
        net = _DGNet(x.shape[1]).to(device)
        sd = x.std(axis=0)
        sd[sd == 0] = 1.0
        net.mu.copy_(torch.tensor(x.mean(axis=0), dtype=torch.float32))
        net.sd.copy_(torch.tensor(sd, dtype=torch.float32))
        net.y_mu.fill_(float(y.mean()))
        net.y_sd.fill_(float(y.std()))
        xt = torch.tensor((x - x.mean(axis=0)) / sd, dtype=torch.float32, device=device)
        yt = torch.tensor((y - y.mean()) / y.std(), dtype=torch.float32, device=device)
        # Members are trained separately on standardized data, as the session did.
        for i, member in enumerate(net.members):
            print(f"  member {i}", flush=True)
            torch.manual_seed(self.SEED + i)
            for layer in member:
                if isinstance(layer, nn.Linear):
                    layer.reset_parameters()
            _train(
                member,
                (xt,),
                yt.unsqueeze(1),
                self.EPOCHS,
                self.SEED + i,
                nn.functional.mse_loss,
            )
        self.net = net.eval()
        return self

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = torch.tensor(C.dg_features(df), dtype=torch.float32)
        return _batched(self.net, (x,)).astype(np.float64)

    def save(self) -> None:
        torch.save(self.net.state_dict(), C.MODELS_DIR / "dg.pt")

    @classmethod
    def load(cls) -> "DomainGuidedMLP":
        net = _DGNet(len(C.DG_FEATURES))
        net.load_state_dict(torch.load(C.MODELS_DIR / "dg.pt", map_location="cpu"))
        return cls(net.eval())

    def to_onnx(self) -> bytes:
        return _export(self.net.cpu(), (torch.zeros(1, len(C.DG_FEATURES)),), ["x"])


# ---------------------------------------------------------------------------
# Physics-bounded MLP, one link of lookback
# ---------------------------------------------------------------------------

K_POT = physics.MASS_KG * physics.G * physics.MI_TO_M / 100.0 / physics.J_PER_GGE
ETA = physics.ETA_DRIVE
ETA_MIN = physics_checks.ETA_DRIVE_MIN
LENGTH_SCALE_MI = 0.05
MIN_MS = 1e-3
GRADE_SLACK_REF = 1.0


def _kinetic(speed_mph: Tensor) -> Tensor:
    v = speed_mph * physics.MPH_TO_MS
    return 0.5 * physics.EFFECTIVE_MASS_KG * v**2 / physics.J_PER_GGE


def _softplus(x: Tensor) -> Tensor:
    """softplus, spelled out: onnxruntime has no float64 Softplus kernel."""
    return torch.log(1.0 + torch.exp(-torch.abs(x))) + torch.clamp(x, min=0.0)


class _PBNet(nn.Module):
    """bev-aug31/train.py `PhysicsNet`, unchanged except the regen gate.

    E = d * (A + B*g+ - C*g-) + T, each head squashed into its legal interval.
    The network sees neither the link's own grade nor its own length.
    """

    def __init__(
        self,
        n_features: int,
        wide_gate: bool = False,
        entry_cap: bool = False,
        regen_growth: bool = False,
        load_efficiency: bool = False,
    ) -> None:
        super().__init__()
        self.load_efficiency = load_efficiency
        self.wide_gate = wide_gate
        self.entry_cap = entry_cap
        self.regen_growth = regen_growth
        self.body = nn.Sequential(
            nn.Linear(n_features, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
        )
        bias = [0.0, 0.0, 0.0, -3.0, -3.0, -3.0, 0.0]
        if regen_growth:
            bias += [-3.0, 0.0]
        if load_efficiency:
            bias += [0.0]
        self.head = nn.Linear(HIDDEN, len(bias))
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.copy_(torch.tensor(bias))
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sd", torch.ones(n_features))

    def forward(self, x: Tensor, raw: Tensor) -> Tensor:
        p = self.parts(x, raw)
        return p["cruise"] + p["climb"] - p["descent"] + p["speed_up"] - p["braking"]

    def parts(self, x: Tensor, raw: Tensor) -> dict[str, Tensor]:
        """Each term of the energy rate (GGE per mile), and the dials behind them.

        rate = cruise + climb - descent + speed_up - braking. The dials are the
        network's outputs squashed to (0, 1); everything else is fixed physics.
        """
        heads = self.head(self.body((x - self.mu) / self.sd)).double().unbind(dim=-1)
        a, b, c, t, u, w, lam = heads[:7]
        speed, grade, miles, prev = raw.double().unbind(dim=-1)

        v = speed * physics.MPH_TO_MS
        resistance = (
            (
                physics.CRR * physics.MASS_KG * physics.G
                + 0.5 * physics.AIR_DENSITY * physics.CDA_M2 * v**2
            )
            * physics.MI_TO_M
            / physics.J_PER_GGE
        )
        accessory = (
            physics.ACCESSORY_WATTS
            * (physics.MI_TO_M / torch.clamp(v, min=MIN_MS))
            / physics.J_PER_GGE
        )
        transient = physics.TRANSIENT_KINETIC_MULTIPLE * _kinetic(speed)

        # With `load_efficiency` the drivetrain is anywhere from its worst to its
        # best efficiency, as in the simulator, instead of always at its best.
        eta_low = ETA_MIN if self.load_efficiency else ETA
        floor = 0.5 * resistance
        ceiling = resistance / eta_low + accessory
        rate_flat = floor + (ceiling - floor) * torch.sigmoid(a)

        up = torch.clamp(grade, min=0.0)
        down = torch.clamp(-grade, min=0.0)
        slack = (ceiling - rate_flat) * torch.clamp(up / GRADE_SLACK_REF, max=1.0)
        climb = K_POT * up + torch.sigmoid(b) * (
            K_POT * up * (1.0 / eta_low - 1.0) + slack
        )
        if self.load_efficiency:
            # A descent saves energy two ways. Up to the grade where gravity
            # carries the whole road load, each unit of potential energy is a
            # unit the motor no longer has to deliver, and the motor's losses
            # on it go too: worth more than the unit itself. `shed` is those
            # losses, no more than the flat cruise actually has. Beyond that
            # grade the rest comes back through regen, at ETA at best.
            potential = K_POT * down
            offset = torch.minimum(potential, resistance)
            shed = torch.minimum(
                torch.clamp(rate_flat - resistance, min=0.0),
                resistance * (1.0 / ETA_MIN - 1.0),
            )
            saving = torch.sigmoid(c) * offset * (
                1.0 + shed / resistance
            ) + torch.sigmoid(heads[-1]) * ETA * (potential - offset)
        else:
            saving = ETA * K_POT * torch.sigmoid(c) * down

        if self.wide_gate:
            # Entered faster than its average: the link may brake all the way
            # down, so all of the entry kinetic energy is available. Still zero
            # whenever the link is entered no faster than it is driven.
            released = torch.where(prev > speed, _kinetic(prev), torch.zeros_like(prev))
        else:
            released = torch.clamp(_kinetic(prev) - _kinetic(speed), min=0.0)
        scale = LENGTH_SCALE_MI * _softplus(lam)
        growth = torch.sigmoid(w) * torch.exp(-miles / scale)
        # The most a link can give back is what it was handed. `physics.py`
        # sizes that from the average speed alone (eta * 3 * ke(avg)); with the
        # entry speed known, eta * ke(entry) is the exact bound and may be larger.
        cap = ETA * transient
        if self.entry_cap:
            cap = torch.maximum(cap, ETA * _kinetic(prev))
        regen = torch.sigmoid(u) * torch.minimum(released, cap)
        if self.regen_growth:
            # Braking takes distance: a short link collects only part of the
            # energy released, the same shape the transient term already has.
            w2, lam2 = heads[7:9]
            regen = regen * (
                1.0
                - torch.sigmoid(w2)
                * torch.exp(-miles / (LENGTH_SCALE_MI * _softplus(lam2)))
            )
        dials = {
            "cruise": torch.sigmoid(a),
            "climb_loss": torch.sigmoid(b),
            "descent_gentle": torch.sigmoid(c),
            "speed_up": torch.sigmoid(t),
            "braking": torch.sigmoid(u),
        }
        if self.load_efficiency:
            dials["descent_steep"] = torch.sigmoid(heads[-1])
        return {
            "floor": floor,
            "ceiling": ceiling,
            "cruise": rate_flat,
            "climb": climb,
            "descent": saving,
            "speed_up": (transient / ETA) * torch.sigmoid(t) * (1.0 - growth) / miles,
            "braking": regen / miles,
            **{f"dial_{k}": v for k, v in dials.items()},
        }


class PhysicsBoundedMLP:
    key = "pb"
    EPOCHS = 300
    SEED = 0
    #: Which of `common.PB_NET_FEATURES` the network sees.
    NET = list(C.PB_NET_FEATURES)
    WIDE_GATE = False
    ENTRY_CAP = False
    REGEN_GROWTH = False
    LOAD_EFFICIENCY = False
    #: Share of the loss weighted by link length. 0 is plain MSE on the rate,
    #: which counts a 0.01 mi link as much as a 0.5 mi one.
    LENGTH_WEIGHT = 0.0

    @classmethod
    def _net(cls) -> _PBNet:
        return _PBNet(
            len(cls.NET),
            cls.WIDE_GATE,
            cls.ENTRY_CAP,
            cls.REGEN_GROWTH,
            cls.LOAD_EFFICIENCY,
        )

    @classmethod
    def _x(cls, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x, raw = C.pb_features(df)
        idx = [C.PB_NET_FEATURES.index(f) for f in cls.NET]
        return np.ascontiguousarray(x[:, idx]), raw

    def __init__(self, net: _PBNet | None = None) -> None:
        self.net = net

    def fit(self, df: pd.DataFrame) -> "PhysicsBoundedMLP":
        device = _device()
        torch.manual_seed(self.SEED)
        x, raw = self._x(df)
        y = df[C.TARGET].to_numpy()
        net = self._net().to(device)
        net.mu.copy_(torch.tensor(x.mean(axis=0)))
        net.sd.copy_(torch.tensor(np.maximum(x.std(axis=0), 1e-6)))
        y_scale = float(y.std())
        miles = raw[:, C.PB_RAW.index("miles")]
        weight = (1.0 - self.LENGTH_WEIGHT) + self.LENGTH_WEIGHT * miles / miles.mean()
        target = np.stack([y, weight], axis=1)
        _train(
            net,
            (
                torch.tensor(x, device=device),
                torch.tensor(raw, dtype=torch.float32, device=device),
            ),
            torch.tensor(target, dtype=torch.float32, device=device),
            self.EPOCHS,
            self.SEED,
            lambda pred, t: torch.mean(t[:, 1] * ((pred - t[:, 0]) / y_scale) ** 2),
        )
        self.net = net.eval()
        return self

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x, raw = self._x(df)
        return _batched(self.net, (torch.tensor(x), torch.tensor(raw))).astype(
            np.float64
        )

    def save(self) -> None:
        torch.save(self.net.state_dict(), C.MODELS_DIR / f"{self.key}.pt")

    @classmethod
    def load(cls) -> "PhysicsBoundedMLP":
        net = cls._net()
        net.load_state_dict(
            torch.load(C.MODELS_DIR / f"{cls.key}.pt", map_location="cpu")
        )
        return cls(net.eval())

    def to_onnx(self) -> bytes:
        dummy = (
            torch.zeros(1, len(self.NET)),
            torch.ones(1, len(C.PB_RAW), dtype=torch.float64),
        )
        return _export(self.net.cpu(), dummy, ["x", "raw"])


# ---------------------------------------------------------------------------


@torch.no_grad()
def _batched(
    net: nn.Module, inputs: tuple[Tensor, ...], size: int = 1 << 16
) -> np.ndarray:
    device = next(net.parameters()).device
    outs = []
    for start in range(0, inputs[0].shape[0], size):
        outs.append(net(*(t[start : start + size].to(device) for t in inputs)).cpu())
    return torch.cat(outs).numpy()


def _export(net: nn.Module, dummy: tuple[Tensor, ...], names: list[str]) -> bytes:
    import io

    buf = io.BytesIO()
    torch.onnx.export(
        net.eval(),
        dummy,
        buf,
        input_names=names,
        output_names=["rate"],
        dynamic_axes={n: {0: "batch"} for n in [*names, "rate"]},
        opset_version=17,
        dynamo=False,
    )
    return buf.getvalue()


class PhysicsBoundedStrictMLP(PhysicsBoundedMLP):
    """Variant: the network sees nothing that tracks the current link's grade or
    length when the route is steady. `prev_grade_percent` and `prev_miles` equal
    the link's own grade and length mid-cruise, which lets the heads vary with
    them and reopens the checks the structure otherwise closes."""

    key = "pbs"
    NET = [
        f for f in C.PB_NET_FEATURES if f not in ("prev_grade_percent", "prev_miles")
    ]


class PhysicsBoundedWideGateMLP(PhysicsBoundedStrictMLP):
    """Strict inputs, and the regen term may use all of the entry kinetic
    energy when the link is entered faster than its average speed."""

    key = "pbw"
    WIDE_GATE = True


class PhysicsBoundedEntryCapMLP(PhysicsBoundedWideGateMLP):
    """Wide gate, and the regen cap raised to the entry kinetic energy."""

    key = "pbe"
    ENTRY_CAP = True


class PhysicsBoundedRegenGrowthMLP(PhysicsBoundedEntryCapMLP):
    """Entry cap, and the regen term grows with link length. Without that the
    credit for braking is a fixed energy, so its rate goes as 1/length: too much
    on the shortest links and too little on 0.02-0.2 mi ones, which left the
    model 3.6% high in total energy. The loss is weighted by link length so
    the fit follows energy rather than the many very short links."""

    key = "pbr"
    REGEN_GROWTH = True
    LENGTH_WEIGHT = 1.0


class PhysicsBoundedLoadMLP(PhysicsBoundedRegenGrowthMLP):
    """Regen growth, and a drivetrain whose efficiency varies with load.

    The earlier variants hold the drivetrain at its peak efficiency, which
    caps what a descent can save at ETA times its potential energy. In the
    simulator a gentle descent saves more than its potential energy, because
    the motor stops delivering that work and stops losing energy on it. This
    variant allows that, within `physics_checks`. It can then price a gentle
    hill below flat ground, by no more than the flat cruise's own losses."""

    key = "pbl"
    LOAD_EFFICIENCY = True


# ---------------------------------------------------------------------------
# The plain MLP, clamped
# ---------------------------------------------------------------------------


class _ClampNet(nn.Module):
    """The plain MLP's rate, clipped to what the link could physically cost.

    The limits are the range the physics-bounded MLP's structure can reach, so
    the two models live in the same envelope: one by construction, this one by
    cutting off whatever falls outside.
    """

    def __init__(self, inner: _DGNet) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: Tensor, raw: Tensor) -> Tensor:
        rate = self.inner(x).double()
        speed, grade, miles, prev = raw.double().unbind(dim=-1)
        v = speed * physics.MPH_TO_MS
        resistance = (
            (
                physics.CRR * physics.MASS_KG * physics.G
                + 0.5 * physics.AIR_DENSITY * physics.CDA_M2 * v**2
            )
            * physics.MI_TO_M
            / physics.J_PER_GGE
        )
        accessory = (
            physics.ACCESSORY_WATTS
            * (physics.MI_TO_M / torch.clamp(v, min=MIN_MS))
            / physics.J_PER_GGE
        )
        transient = physics.TRANSIENT_KINETIC_MULTIPLE * _kinetic(speed)
        climb = K_POT * torch.clamp(grade, min=0.0)
        fall = K_POT * torch.clamp(-grade, min=0.0)

        # Most: road load and the climb at the worst efficiency, accessories,
        # and a launch.
        high = (resistance + climb) / ETA_MIN + accessory + transient / ETA / miles
        # Least: half the road load plus the lift, less the most a descent can
        # save and the most that braking into the link can return.
        offset = torch.minimum(fall, resistance)
        released = torch.where(prev > speed, _kinetic(prev), torch.zeros_like(prev))
        braking = torch.minimum(
            released, torch.maximum(ETA * transient, ETA * _kinetic(prev))
        )
        low = (
            0.5 * resistance
            + climb
            - offset / ETA_MIN
            - ETA * (fall - offset)
            - braking / miles
        )
        return torch.maximum(torch.minimum(rate, high), low)


class ClampedMLP(DomainGuidedMLP):
    """`DomainGuidedMLP` with its output clipped to the physical envelope.

    Not trained separately: it wraps the plain MLP's weights (models/dg.pt).
    """

    key = "dgc"

    def fit(self, df: pd.DataFrame) -> "ClampedMLP":
        path = C.MODELS_DIR / "dg.pt"
        if path.exists():
            self.net = DomainGuidedMLP.load().net
            return self
        super().fit(df)
        return self

    def save(self) -> None:
        if not (C.MODELS_DIR / "dg.pt").exists():
            torch.save(self.net.state_dict(), C.MODELS_DIR / "dg.pt")

    @classmethod
    def load(cls) -> "ClampedMLP":
        return cls(DomainGuidedMLP.load().net)

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = torch.tensor(C.dg_features(df), dtype=torch.float32)
        raw = torch.tensor(C.pb_features(df)[1])
        return _batched(_ClampNet(self.net), (x, raw)).astype(np.float64)

    def to_onnx(self) -> bytes:
        dummy = (
            torch.zeros(1, len(C.DG_FEATURES)),
            torch.ones(1, len(C.PB_RAW), dtype=torch.float64),
        )
        return _export(_ClampNet(self.net.cpu()), dummy, ["x", "raw"])


ALL = [
    RandomForest,
    DomainGuidedMLP,
    ClampedMLP,
    PhysicsBoundedMLP,
    PhysicsBoundedStrictMLP,
    PhysicsBoundedWideGateMLP,
    PhysicsBoundedEntryCapMLP,
    PhysicsBoundedRegenGrowthMLP,
    PhysicsBoundedLoadMLP,
]
