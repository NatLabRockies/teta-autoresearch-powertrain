# powertrain-architecture

**Question.** Does each vehicle and powertrain need its own model architecture, or do
architectures carry across vehicles and powertrain types? A BEV regenerates on braking and an ICE
does not, so they may want different models; within a powertrain, a 2017 Bolt and a 2022 Model 3
may or may not.

**Status.** Planned. Sessions will be created from the teta-autoresearch release after `v0.4.0`,
the one that makes the template problem-agnostic, so that the RouteE problem comes entirely from
this study's overlay.

## Design

One session per vehicle, each free to find its own model, run unattended with Claude Opus 5.5.
Comparing what the sessions converge on shows which architectural choices carry across the
vehicles of a powertrain and across powertrains. Two light-duty vehicles per powertrain, eight
sessions at once:

| Powertrain | Vehicles                                     | Why these                                        |
| ---------- | -------------------------------------------- | ------------------------------------------------ |
| BEV        | 2017 Chevrolet Bolt, 2022 Tesla Model 3 RWD  | older and newer BEV; on-road Bolt data later     |
| PHEV       | 2017 Toyota Prius Prime, 2016 Chevrolet Volt | each session covers both operating modes         |
| HEV        | 2016 Toyota Prius, 2022 Toyota RAV4 Hybrid   | car and SUV                                      |
| ICE        | 2016 Toyota Camry, 2022 Toyota RAV4 XLE      | RAV4 XLE pairs with the RAV4 Hybrid: same body   |

A PHEV is two datasets, charge-depleting and charge-sustaining, so its session trains and is
scored on both, and each experiment costs two time budgets. The modes have been kept as separate
models in the past because it is simplest to run charge-depleting until the battery is spent and
then switch. These sessions are told that is not required: one model may serve both, for example
by predicting fuel and electrical energy as two targets and handling the switch itself.

A later phase can add one shared session per powertrain, and one across all of them, to test a
single recipe directly.

## Files

```
launch.toml               the harness `study` runner's manifest: sessions, agent, Slurm (teta)
study.toml                provenance: harness release, dataset checksums, imported sessions
overlay/                  laid over the template scaffold in every session tree
  contract.py             inputs (speed, grade, distance, one link of lookback), target, split by trip
  validator/metrics.py    rmse, trip_rmse, link_nrmse, trip_nrmse
  domain.md               the problem as the agent reads it
  train.py                the starting model: a small MLP on speed and grade
  tools/test_contract.py  tests of the contract and metrics
scripts/prepare_data.py   routee-pipeline outputs -> processed/<dataset>.parquet (to do)
```

## Metrics

Keeps are judged on `link_nrmse` and `trip_nrmse`, routee-powertrain's normalized RMSE: RMSE of
energy (rate × miles) divided by the mean actual energy, per link and per trip. They are
scale-free, so they compare across powertrains and make a PHEV session's mean weigh both modes
equally, and being in energy they count each link's error in proportion to its length. `rmse`
(GGE/mile) and `trip_rmse` (GGE) are reported for reading. The mean in the denominator is signed,
as in routee-powertrain, so regeneration lowers a BEV's mean and makes the same absolute error a
slightly larger fraction: keep that in mind when comparing BEVs with ICE vehicles.

## Data

From the routee-pipeline outputs, `/projects/teta/data/routee-pipeline/outputs/outputs/`:

- `validate_training_data/<run>/training_ready/<vehicle>/part_*.parquet`, one run per WM1 day
  (`dt=2020-11-01` to `11-07`). Use the September pass (tagged `gen:nodist`, which only changed
  which features training used), the only pass with all seven days for every vehicle.
- HEVs also have a `wm1_hev_net_targets` batch. To confirm with jhoshiko: whether its `fuel_gge`
  already nets in the battery.
- FASTSim vehicle files: `/projects/teta/data/routee-pipeline/fastsim_vehicles/07_31_26/`.

`scripts/prepare_data.py` (to do) will:

- rename to the contract's columns (`trip_id` → `journey_id`, `grade_pct` → `grade_percent`,
  `distance_mi` → `miles`) and number the links of each trip in order as `link_start_time`;
- write `energy_rate_gge`, net GGE per mile, and its parts `fuel_rate_gge` and
  `electric_rate_gge` (electricity at 33.705 kWh/GGE);
- keep a subset of trips small enough that a model trains well inside the 10-minute budget,
  sized by timing the baseline;
- keep **exactly the same trips in every dataset**. All the vehicles drove the same traces, so
  this controls for driving across vehicles, and because the split depends only on which trips
  exist, every dataset then holds out the same trips: a PHEV model trained on both modes cannot
  see a trip held out from either;
- write `~/data/routee-powertrain/processed/<dataset>.parquet` and record each file's sha256 in
  `study.toml`.

## Running

From a teta-autoresearch checkout at the pinned release:

```bash
export CONDA_OVERRIDE_CUDA=12.0           # on a node without a CUDA driver
export CLAUDE_CODE_OAUTH_TOKEN=...        # from `claude setup-token`
pixi run study create  <this repo>/studies/powertrain-architecture/launch.toml
pixi run study launch  <this repo>/studies/powertrain-architecture/launch.toml
pixi run study status  <this repo>/studies/powertrain-architecture/launch.toml
```

Import each finished tree here as the root README describes.
