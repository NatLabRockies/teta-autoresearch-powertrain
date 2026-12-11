# Domain

## Context

Our training data represents simulated vehicle runs over real-world drive-cycle traces (1 Hz
GPS traces from the WM1 dataset, simulated in FASTSim 3). At each point we simulate the vehicle
dynamics and get an energy estimate for that point. We aggregate the point-level results up to
the road segment ("link") level, so each row is one link of one trip, with its average speed,
average grade and length.

This study compares **vehicles and powertrains**: battery electric (BEV), plug-in hybrid
(PHEV), hybrid (HEV) and conventional (ICE) light-duty vehicles, all simulated over the same
traces. Each dataset is one vehicle; `session.toml` lists the ones this session covers. A PHEV
is two datasets, one per operating mode: `..._Charge_Depleting` (running on the battery) and
`..._Charge_Sustaining` (holding the battery's charge and running on fuel).

The two PHEV modes are separate datasets because that is the simplest way to apply them: run the
charge-depleting model until the battery is spent, then switch to the charge-sustaining one. A
session is **not** required to keep two separate models. `train_one` is told which dataset it is
fitting and may load the training rows of the other mode too, so one model can serve both: for
example, a model that predicts fuel and electrical energy as two targets and handles the switch
between them in its own logic. Each dataset must still get its own ONNX file, scored on that
dataset's held-out trips.

The target, `energy_rate_gge`, is net energy per mile in gasoline-gallon equivalent for every
powertrain, with electricity converted at 33.705 kWh/GGE. What shapes it differs by powertrain:

- **BEV, PHEV charge-depleting**: link energy can be **negative** (regenerative braking), so the
  target is asymmetric and heavy-tailed.
- **HEV, PHEV charge-sustaining**: fuel plus a battery term that charges and discharges along the
  trip. Over a link the battery term can be large either way, even though it nets out over a
  trip.
- **ICE**: fuel only, never negative, with idle and low-speed losses an electric drive does not
  have.

Every dataset also carries the target's two parts, `fuel_rate_gge` and `electric_rate_gge` (each
in GGE per mile; they sum to `energy_rate_gge`, and one of them is zero for a BEV or an ICE).
They are not model inputs, since nothing at inference time knows them, but `train.py` may use
them as training targets.

## Model inference environment

When we apply these models we have limited data, which is why we are developing them. Our
inference environment has the following features:

- Average speed over the link, either the posted speed or an average from probe data.
- Average road gradient over the link, from the elevation difference of its endpoints or from
  probe data sampled along it.
- Link distance.
- Geometry: the link geometry as WKB in EPSG:4326.

`contract.py` is the binding version of this list: its `INPUT_COLUMNS` are exactly what a model
receives at validation, and nothing else can reach it. From the geometry it gives two derived
values: `sinuosity` (road length over straight-line length, 1 for a straight link) and
`turn_degrees` (the angle turned entering the link from the previous one). With one link of
lookback the inputs are:

| input                                                                  | meaning                                                             |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `speed_mph`, `grade_percent`, `miles`, `sinuosity`                     | the link itself                                                     |
| `turn_degrees`                                                         | turn from the previous link into this one; 0 on a trip's first link |
| `prev_speed_mph`, `prev_grade_percent`, `prev_miles`, `prev_sinuosity` | the previous link; 0 when there is none                             |
| `has_prev`                                                             | 1 when there is a previous link                                     |

The link's traversal time is not an input: it is length over speed, and in the data it is also a
count of whole 1 Hz samples (a quarter of links read 0 s), an artifact the router does not have.

Think of applying these models during a shortest-path search where we only have limited
information. If you consider any kind of link sequencing, we only have the context of links
already traversed and know nothing about the links that might come next. The contract gives one
link of lookback, and that is the limit: more lookback would multiply the search's labels and
its memory, and the next link is not known at all.

Acceleration and driver behavior have a significant impact on energy use, but we cannot capture
them explicitly in the inference environment, since we only have link-level measurements.

We run energy inference at every link traversal in the search, so inference has to be cheap. We
want as much accuracy as we can get without a model that is expensive to evaluate.

## What counts as better

The validator returns link and trip errors twice: in physical units (`rmse` in GGE/mile,
`trip_rmse` in GGE) and normalized (`link_nrmse`, `trip_nrmse`). The normalized metrics are RMSE
of _energy_ (rate × miles) divided by the mean actual energy, at the link and the trip level, as
routee-powertrain reports them. Working in energy rather than rate counts each link's error in
proportion to its length, which is how errors add up along a route.

A change is a keep only if it Pareto-dominates the current best on both `link_nrmse` and
`trip_nrmse`. The unit-bearing metrics are there to read and report.

In a session with several datasets, the `metrics:` line is the mean across them, and the mean of
the normalized metrics is what must Pareto-dominate. They are scale-free, so each dataset counts
equally whatever energy it uses; the unit-bearing means are not, so do not judge a keep by them.
In addition, no single dataset's `link_nrmse` or `trip_nrmse` may rise by more than 2% of its
value at the current best (see the `by_dataset:` line): a recipe that helps on average by
sacrificing one dataset is a discard.

## Physical plausibility

Every result also reports `physics_pass`, from `validator/physics.py`: the model is asked about a
synthetic sweep of links (5–70 mph, grades to ±10%, lengths from 0.01 to 5 miles, ten times the
longest training link) and must obey nine physical laws for this vehicle, using its FASTSim
constants from `vehicles.toml`. Among them: a climb costs at least its potential energy more than
flat road; steeper is never cheaper; a hill and its return cannot cost less than their road load;
a longer link costs more; a descent cannot return more than the vehicle can recover (nothing, for
a conventional, whose engine never stops); and no link costs more than it could possibly demand.
Each sweep link is scored as a trip's first link and again after an identical link, as most links
in a route are; a model must pass both.

**A run with `physics_pass: 0.0` on any dataset is a discard**, however good its errors. The
`run.log` detail block names each failed check and its worst case. `physics_violation_rate` and
`long_link_violation_rate` say how far a failing model is from passing.

The starting `train.py` passes by construction: it is the physics-bounded MLP from an earlier
study, where a formula prices each link and the network only sets bounded dials inside it, so the
laws hold for any weights. That holds only while the network sees nothing that tracks the link's
own grade or length. `prev_grade_percent` and `prev_miles` equal them mid-route, and feeding them
to the network broke the guarantee in that study. Other model families are allowed; they must
pass the checks too.

Two things about the data a model should know. The checks describe steady driving, and the data's
averages are not steady: at a given average speed, a climbing link is more often one where the
vehicle slows down, so its average cost already includes released kinetic energy. That is what
the lookback inputs are for. And the HEV and charge-sustaining targets count battery energy one
for one with fuel, so over a link the engine charging the battery shows up as extra energy.

## Constraints

Do not filter or remove data points to reduce error. The model must predict every value in the
dataset, including extreme energy rates such as heavy regenerative braking. Filtering outliers
lowers RMSE without improving the model's predictive capability.

Do not include a feature like link position: at inference time we do not know where a link sits
in the whole trajectory.

In past RouteE work, using link distance as a feature biased random-forest models, and we got
better results predicting the energy rate from the other features alone. Distance is still an
input you may use, but treat any gain from it with suspicion and check that it holds at the trip
level.
