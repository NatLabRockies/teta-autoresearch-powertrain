# Study: physics-bounded energy model

Part of [teta-autoresearch-powertrain](../../README.md). Harness: `teta-autoresearch`
[`v0.2.0`](https://github.com/NatLabRockies/teta-autoresearch/tree/c4dcd724fe887bd4f95de973fb388fe549ed03da)
(`c4dcd72`), pinned in [study.toml](study.toml).

## What is this?

A single session (`bev-aug31`) asking whether an autoresearch agent can produce a link energy
model that obeys physical law, not just a low error. Before the session, the operator added
[`physics.py`](physics-bounded/physics.py), which checks predictions over a synthetic sweep of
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

## Layout

directory | description
--- | ---
[physics-bounded/](physics-bounded/PROVENANCE.md) | imported session tree, full history; start with its `PROVENANCE.md`
[physics-bounded/analysis/](physics-bounded/analysis/) | post-hoc analysis: RF/CNN baselines, physics fit, hill diagnostics (added after the session in `0cf01a0`). Figures are not committed; `analysis/plots.py` writes them to `analysis/figures/`
study.toml | harness version pin and session manifest

```bash
git log --oneline import/physics-bounded-bev-aug31   # all 99 commits of the session
```
