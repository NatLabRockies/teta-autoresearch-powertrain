# Data

Datasets are **not stored in this repository**, and they are not symlinked into it either.
Each study names the dataset it used, with a sha256, in its `study.toml`. Add a section here when
a study uses a new dataset.

## 2017 Chevy Bolt BEV

Used by every study so far. It lives at:

```
~/data/routee-bev/processed/2017_Chevy_Bolt.parquet
sha256 420b0d4d5997c2663ef050b326fd535ee9af474970030b814c535120facb738d
```

## RouteE powertrain datasets

Used by [powertrain-architecture](../studies/powertrain-architecture/README.md). One file per
vehicle, or per operating mode for a PHEV, written from the routee-pipeline FASTSim outputs by
that study's `scripts/prepare_data.py`:

```
~/data/routee-powertrain/processed/<dataset>.parquet
```

The columns are those of the Bolt BEV schema below, plus `fuel_rate_gge` and `electric_rate_gge`,
the two parts of `energy_rate_gge` (GGE per mile, electricity at 33.705 kWh/GGE). Every dataset
holds the same trips. Checksums are recorded in the study's `study.toml`.

## Why it lives outside every git repo

Every session tree reaches its dataset through a symlink, so wherever that symlink lands is reachable from
inside a run. If it lands inside a git repository, `git -C data log` and `git -C data tag -l`
expose that repository's entire history from within a tree that is otherwise isolated.

`tools/new_tree.sh` in the harness warns at
creation time if `--data` resolves inside a repository.

## Bolt BEV schema

One row per road-segment ("link"), from simulated 1 Hz drive-cycle traces for a 2017 Chevy Bolt
aggregated to the segment level.

| column | meaning |
| --- | --- |
| `journey_id` | identifies the trip a link belongs to |
| `link_start_time` | orders links within a journey |
| `speed_mph` | average speed over the link |
| `grade_percent` | average road gradient over the link |
| `miles` | link distance |
| `time_seconds` | link traversal time |
| `geometry` | link geometry, WKB, EPSG:4326 |
| `energy_rate_gge` | **target** — energy per mile in gasoline-gallon-equivalent |

`energy_rate_gge` is negative wherever regenerative braking returns energy to the battery. Those
rows are the heavy tail, they are the hardest to predict, and deleting them is the exploit the
`domain.md` of the domain-guided arm (`studies/usrse26-domain-context`) forbids.

`journey_id` and `miles` do double duty: both are needed by `harness.evaluate()` to roll link
predictions up into trip totals for `trip_rmse`.

`link_start_time`, `link_end_time`, `time_seconds`, `n_points` and `energy_gge` exist only
because the data was aggregated from simulated 1 Hz traces. None of them has an inference-time
counterpart, which is why the usrse26 study's
[`audit/contract.py`](../studies/usrse26-domain-context/audit/contract.py) gives anything derived from them its own `TRACE`
tier rather than treating it as a memory-cost question.
