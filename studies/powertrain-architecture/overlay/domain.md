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
receives at validation, and nothing else can reach it. Geometry is not among them at present.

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
