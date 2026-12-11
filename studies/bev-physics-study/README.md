# Study: physics-bounded BEV energy model

Part of [teta-autoresearch-powertrain](../../README.md). Harness: `teta-autoresearch`
[`v0.2.0`](https://github.com/NatLabRockies/teta-autoresearch/tree/c4dcd724fe887bd4f95de973fb388fe549ed03da)
(`c4dcd72`), pinned in [study.toml](study.toml).

## What is this?

A single session (`bev-aug31`) asking whether an autoresearch agent can produce a link energy
model that obeys physical law, not just a low error. Before the session, the operator added
[`physics.py`](bev-aug31/physics.py), which checks predictions over a synthetic sweep of
speed, grade and length against bounds built from the vehicle's FASTSim constants. The harness
reports `physics_pass`, and `domain.md` turns any run with `physics_pass: 0.0` into a discard.

**This is a follow-on, not a third arm** of the
[US-RSE 2026 study](../usrse26-domain-context/README.md). The agent was deliberately given that
study's learnings and read them. It also ran under different rules: the model may use the whole
trip, and inference cost is not an objective. Do not tabulate it beside those two arms.

| | rmse | trip_rmse | physics_pass |
| --- | --- | --- | --- |
| baseline (exp0) | 0.013345 | 0.003037 | 0.0 |
| best reported (exp45) | 0.005915 | 0.002084 | 1.0 |

Reported by the tree's own harness. There is no independent audit of this study.

**Status: closed.** What was learned during and after the session is in
[learnings.md](bev-aug31/learnings.md), including what to carry into the next study: a
physics-bounded model trained for several powertrains. How these models behave inside a router
is left for a separate study.

## Layout

directory | description
--- | ---
[bev-aug31/](bev-aug31/PROVENANCE.md) | imported session tree, full history; start with its `PROVENANCE.md`
[bev-aug31/analysis/](bev-aug31/analysis/) | post-hoc analysis: RF/CNN baselines, physics fit, hill diagnostics (added after the session in `65e3069`). Trained baseline models and figures are not committed; see below
[bev-aug31/analysis/compass/](bev-aug31/analysis/compass/README.md) | the physics-bounded MLP cut down to one link of lookback, against the RF, a plain MLP and the published registry models: accuracy, physics checks tested on FASTSim, known defects, literature
study.toml | harness version pin and session manifest

```bash
git log --oneline import/physics-bounded-bev-aug31   # all 99 commits of the session
```

## Regenerating the analysis artifacts

The retrained RouteE baselines (`analysis/models/{rf,cnn}/model.onnx`) and the figures
(`analysis/figures/*.png`) are not committed. Each model's `metadata.json` is kept, recording how
it was trained (routee-powertrain 2.0.2), and so are the logs and `baseline_physics.json`, which
hold the numbers the committed write-ups quote.

The baseline scripts run in the
[routee-powertrain](https://github.com/NatLabRockies/routee-powertrain) `gpu` pixi environment.
The figures use this tree's own environment. All scripts need the dataset (see
[data/README.md](../../data/README.md)) reachable through the tree's `data` symlink.

```bash
A=~/repos/teta-autoresearch-powertrain/studies/bev-physics-study/bev-aug31/analysis

# 1. retrain the RF and CNN baselines on the harness's seed-42 split -> $A/models/{rf,cnn}
cd ~/repos/routee-powertrain
pixi run -e gpu python $A/train_baselines.py          # --only rf|cnn to train one

# 2. score them and run the physics checks
pixi run -e gpu python $A/export_baselines.py --out $A/baselines.parquet
pixi run -e gpu python $A/validate_baselines.py --out $A/baseline_physics.json

# 3. fit the physics MLP checkpoint (model.pt, committed) if missing, then draw the figures
cd $A/..
pixi run python analysis/fit.py                      # only if analysis/model.pt is absent
pixi run python analysis/plots.py                    # -> analysis/figures/
```

A retrain will not reproduce the original files byte for byte. In particular, the CNN trains on
GPU, so expect small differences from the committed `baseline_physics.json` and logs. Step 2
overwrites `baseline_physics.json`; check the diff before committing it.
