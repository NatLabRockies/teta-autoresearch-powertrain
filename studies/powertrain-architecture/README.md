# powertrain-architecture

**Question.** Does each vehicle and powertrain need its own model architecture, or do
architectures carry across vehicles and powertrain types? A BEV regenerates on braking and an ICE
does not, so they may want different models; within a powertrain, a 2017 Bolt and a 2022 Model 3
may or may not.

**Status.** Planned. Sessions will be created from teta-autoresearch `v0.4.0` (`3b2459b`), the
release that makes the template problem-agnostic, so the RouteE problem comes entirely from this
study's overlay.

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
  contract.py             inputs (speed, grade, distance, sinuosity, turn, one link of lookback),
                          target, split by trip
  validator/metrics.py    rmse, trip_rmse, link_nrmse, trip_nrmse; calls the physics checks
  validator/physics.py    physics checks over a synthetic sweep, for every powertrain
  vehicles.toml           each dataset's FASTSim constants, read by the checks and the model
  domain.md               the problem as the agent reads it
  train.py                the starting model: bev-physics-study's physics-bounded MLP, generalized
  tools/test_contract.py  tests of the contract and metrics
  tools/test_physics.py   tests of the physics checks
scripts/vehicle_constants.py  FASTSim vehicle files -> overlay/vehicles.toml
scripts/check_physics.py      runs FASTSim itself, and the data's own averages, through the checks
scripts/prepare_data.py   routee-pipeline outputs -> processed/<dataset>.parquet (to do)
```

## Physics checks

`validator/physics.py` descends from bev-physics-study's checker, with the corrections made there
after FASTSim failed two of its checks, and is generalized to every powertrain. What changed and
why:

- **Constants per vehicle**, from the FASTSim file that simulated each dataset
  (`scripts/vehicle_constants.py`), instead of the Bolt's.
- **Efficiency as a range.** Ceilings divide by the worst source-to-wheel efficiency and floors
  use the best. The range is narrow for a battery path (0.81–0.92) and wide for an engine
  (0.08–0.39), so the bounds are much looser for fuel.
- **What each powertrain recovers.** A conventional has no regen (energy never negative, and a
  descent saves at most the flat link's energy), and its engine never stops in these vehicle
  files, so every link burns at least half its accessory fuel. Electrified powertrains recover at
  most the motor's zero-power efficiency times the transmission's (0.62–0.84): FASTSim runs regen
  at the motor's efficiency at zero power.
- **Round trip.** "A hill and its return cost at least the flat pair" is false for an engine,
  which climbs at a far better efficiency than it cruises. The check now requires the pair to
  cost at least its road load over the best efficiency, and at least the worst/best efficiency
  ratio of the flat pair.
- **HEV charging.** An HEV's engine, once on, runs at no less than its peak-efficiency power and
  stores the surplus, which the net target pays for. The ceiling allows that fuel power, a
  descent may shed it, and a climb that diverts charging costs as little as `eta_store_min`
  (motor × battery efficiency) of its potential energy, because stored energy counts one for one.
- **Regen** leaves out the battery's efficiency: regen that powers the accessories never reaches
  the battery.
- **Mid-route.** Each sweep link is scored as a trip's first link and after an identical link,
  so a model whose lookback inputs reopen a violation fails.
- **Tolerance** is relative (1e-6 of the energies compared), so float32 output is not a failure.

### Testing the checks

`scripts/check_physics.py` runs two "models" that must pass (results in `results/`):

| | what it is | result |
| --- | --- | --- |
| `fastsim` | FASTSim 3.1.0 driving each vehicle file at steady speed and grade, all nine checks | 9 of 10 pass |
| `data` | the training data's own mean rate per sweep cell, absolute ceiling and floor | 10 of 10 pass |
| random weights | the starting model with random head weights (40 models), all nine checks | 40 of 40 pass |

The one FASTSim failure is the Prius Prime charge-depleting `climb_floor` at gentle climbs (worst
at 50 mph, 1%). Its motor curve is 0.632 efficient at 0 and 2% load, then rises steeply, and
because FASTSim interpolates efficiency linearly in power, adding output there costs less
electricity than the output added (marginal efficiency 1.21, `em_max_marginal_eff`). That is
the simulator creating energy, so the check stands. Three engine curves have the same artifact at
very low load (`fc_max_marginal_eff` up to 3.4), but HEV engines never run there.

The relational checks cannot be tested on the data: a climbing cell at a given average speed holds
more links that slow down on the way up, so cell means mix in kinetic energy. That is also why an
RF, close to cell means, fails them.

### FASTSim 3.1.0 drops grade after a trace miss

Found while testing the checks, and it affects the training data. `Cycle::init`
(`fastsim-core/src/drive_cycle.rs`) builds the cycle's grade interpolator only if
`self.grade.iter().all(|&g| g != g0)`, where `g0` is the first grade. The first element always
equals `g0`, so the test is always false and every cycle gets a constant interpolator holding its
first second's grade (`any` is almost certainly meant; `elev_interp` likewise). FASTSim reads that
interpolator instead of the cycle's grade after any trace miss, however small, under every
`trace_miss_opts` setting. From a trip's first miss on, it is simulated at its starting grade,
usually about 0. Still present on FASTSim's default branch at `6a07d4d`.

Every routee-pipeline run used FASTSim 3.1.0 (`provenance.duckdb`). Re-simulating 150 real WM1
trips as the pipeline does:

| vehicle | trips losing grade | graded seconds simulated as flat |
| --- | --- | --- |
| 2017 Chevrolet Bolt | 6 of 135 | 3.5% |
| 2016 Toyota Camry | 79 of 150 | 62% |
| 2016 Toyota Prius Two | 57 of 138 | 50% |

Engines miss most (power ramp lag after light load). In the training data, the climb cost per unit
of potential energy falls along the trip for engines: Camry 1.60 in the first 5% of links to 0.56
in the second half, Prius Two 1.28 to 0.54, where an engine needs about 3 or more. Grade response
in the ICE, HEV and charge-sustaining datasets is therefore wrong for much of each trip. The
physics checks hold models to the physics the data should have had. Until the data is
re-simulated with a fixed FASTSim, expect a physics-passing model to look worse on held-out error
for those vehicles than one that learns the flattened grade response.

Two more FASTSim behaviors seen on the way: a BEV starts every trip at maximum SOC and can brake
only as hard as its battery accepts, so a descent from a full battery overspeeds and misses the
trace (which then drops the grade); and the pipeline drops trips FASTSim fails on, per vehicle
(15 of 150 for the Bolt above), so datasets do not hold the same trips unless `prepare_data.py`
intersects them.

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
  `distance_mi` → `miles`, `link_sinuosity` → `sinuosity`, `link_abs_bearing_delta` →
  `turn_degrees`) and number the links of each trip in order as `link_start_time`. Row order
  within a trip is travel order (92% of consecutive rows share a junction, against 1% after a
  shuffle), but the pipeline's DuckDB stages run with `preserve_insertion_order = false`, so
  check this on every pull;
- write `energy_rate_gge`, net GGE per mile, and its parts `fuel_rate_gge` and
  `electric_rate_gge` (electricity at 33.705 kWh/GGE);
- keep a subset of trips small enough that a model trains well inside the 10-minute budget,
  sized by timing the baseline;
- keep **exactly the same trips in every dataset** (intersect them: the pipeline drops the trips
  FASTSim failed on per vehicle). All the vehicles drove the same traces, so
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
