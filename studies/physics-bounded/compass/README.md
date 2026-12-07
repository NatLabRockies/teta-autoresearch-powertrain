# Three energy models under RouteE Compass rules

Part of the [physics-bounded study](../README.md). An analysis built after the sessions, not a
session itself.

## Question

RouteE Compass scores one road edge at a time. When it does, it knows that edge and, at most,
the one edge it came from. This folder compares four link energy models for the 2017 Chevy Bolt
under that rule. "MLP" on its own always means the plain one from the domain-guided session:

| model | where it comes from | inputs |
| --- | --- | --- |
| **Random forest** | routee-powertrain's default RF trainer (20 trees, depth 10) | speed and grade; length only scales the predicted rate to the link. No lookback. This is how RouteE has deployed its RFs |
| **MLP** | final model of the [US-RSE domain-guided session](../../usrse26-domain-context/README.md) (`e315384`) | 11 features, current link + 1 back |
| **Clamped MLP** | the MLP above, with its output clipped to the range the physics-bounded MLP can reach | the MLP's 11 features, plus grade, length and entry speed for the limits |
| **Physics-bounded MLP** | the [physics-bounded session's](../physics-bounded/learnings.md) structured model, cut down to 1 link back (see below) | 6 features + grade, length and entry speed through the formula |

All are trained here on the same training journeys (the clamped MLP reuses the MLP's weights). The question is whether each one
tracks real trips, and whether it behaves physically when a router asks it about edges it never
saw in training.

## Short answer

- **Accuracy.** Both MLPs halve the RF's link error and are much better on regen links. That does
  not carry over to trip totals: the RF's errors cancel along a trip, and its median trip error is
  the lowest of the three. All three are within 1% on total energy.
- **Physics.** The RF and the MLP both break physical law (5 to 7 of 9 checks each).
  Only the physics-bounded MLP passes everything, both at the start of a trip and mid-route.
- **The checks were corrected after testing them on FASTSim itself.** The session's checker
  assumed one drivetrain efficiency, and FASTSim failed two of its nine checks. Three checks are
  revised here ([The physics checks](#the-physics-checks)); FASTSim passes all nine, and the
  counts above are against the revised set. The physics-bounded MLP was then rebuilt to match,
  which halved its error on hills against FASTSim ([In a route search](#in-a-route-search)).
- **Where each one fails.** The RF breaks the gravity checks (climbs too cheap), but its values
  stay inside the envelope. The MLP produces extreme values: on long links it goes
  below the potential-energy floor and down to zero, and on flat ground it predicts net energy
  gain.
- **The cost of the physics.** The physics-bounded model gives up about 10% in link RMSE to the
  plain MLP, and batch-1 inference is about 10× slower than the RF. At batch 512, all three
  cost about 1 µs per link. An earlier version also over-predicted energy below 30 mph by 20%;
  that is fixed (see [below](#the-physics-bounded-model-under-compass-rules)).

| | Random forest | MLP | Clamped MLP | Physics-bounded MLP |
| --- | --- | --- | --- | --- |
| link RMSE (GGE/mi) | 0.0132 | **0.0066** | **0.0066** | 0.0073 |
| link distance-weighted NRMSE (rate RMSE weighted by link length / total energy per mile) | 135% | **70%** | **70%** | 76% |
| regen-link RMSE (GGE/mi) | 0.0190 | **0.0081** | **0.0081** | 0.0090 |
| median trip error | **6.4%** | 7.4% | 7.5% | 7.8% |
| trip RMSE (kWh) | **0.130** | 0.133 | 0.133 | 0.139 |
| trip normalized RMSE (trip energy RMSE / mean) | **8.4%** | 8.6% | 8.6% | 9.0% |
| total energy bias, all held-out trips | **−0.3%** | +0.6% | +0.7% | +0.6% |
| energy bias on links below 30 mph | −2.4% | **+0.2%** | +1.2% | +0.8% |
| physics checks failed: trip start / mid-route | 5 / 5 | 6 / 7 | 4 / 4 | **0 / 0** |
| hill route cheaper than flat (of 28 cases; FASTSim itself: 12) | 11 | 12 | 12 | 0 |
| hill minus flat, error against FASTSim (28 cases) | 39 Wh | 30 Wh | 29 Wh | **13 Wh** |
| µs per link, batch 1 / batch 512 | **16** / 1.3 | 45 / 1.1 | 113 / 1.3 | 167 / 1.3 |

Held-out set: 3,063 whole journeys (320,792 links, 25% of them net regen), never seen in training.
Numbers come from [results/](results/). Inference is timed in ONNX Runtime on one CPU thread and
covers the model only, not building its inputs.

![link error and trip error](../img/compass-scorecard.png)

### The clamped MLP

The cheapest way to stop the MLP producing impossible values is to clip its output. The clamped
MLP does that, using the same limits the physics-bounded MLP's structure can reach, so the two
live in the same envelope: one by construction, the other by cutting off what falls outside.

- **It costs nothing in accuracy.** The clamp changes 0.3% of held-out predictions, and link and
  trip errors are the same as the MLP's.
- **It removes the extreme values.** It no longer fails the flat-energy, absolute-ceiling or
  absolute-floor checks, and on long links it stops at the limit instead of falling to zero
  (the link-length figure below).
- **It does not fix how the model compares one link with another.** It still fails 4 of 9 checks.
  A clamp bounds each prediction on its own, so a climb can still cost less extra than its lift
  energy (26% to 63% of cases), and a longer link can still cost too little more.
- **Inside the limits it is the MLP.** It has the same
  hill errors against FASTSim (29 Wh, against 13 for the physics-bounded MLP).
- **The clamp is most of the per-call cost.** Batch-1 time goes from 45 to 113 µs, which points
  at the float64 limit algebra, the same algebra the physics-bounded MLP runs.

## Checking the story

The story to test: *"Our RF is simple and stateless, so it's fast. The MLP is more
accurate and captures regen better, but it misbehaved physically in Compass. Constraining it
physically gave a model that is still accurate and quick, and that doesn't fail the same way. Why
didn't the RF fail?"*

| claim | verdict |
| --- | --- |
| The RF is simple, stateless and fast | **Holds.** Three inputs and no lookback, so it can be precomputed over a grid. It is the fastest of the three at batch 1 (16 µs), and the gap closes at batch 512 |
| The MLP is more accurate than the RF | **Holds per link** (−50% link RMSE). **Not per trip:** its median trip error is 7.4%, against the RF's 6.4% |
| It follows the cumulative energy curve better and captures regen better | **Regen, yes.** The RF over-predicts regen links by +0.014 GGE/mi on average; the MLP by +0.003. **Cumulative curve, yes mid-trip, no at the end:** the MLP's worst error along a trip is smaller (median 0.08 kWh against the RF's 0.13), but its end-of-trip error is not |
| The MLP violates physical bounds | **Holds.** It fails 6 of 9 checks at trip start and 7 mid-route. Past the training range it predicts net energy gain on flat ground (80% of cases) and less energy than potential energy on climbs (100%) |
| The physics-bounded model is accurate, quick, and doesn't fail that way | **Mostly.** It passes all checks, its link RMSE is −45% vs the RF, and its total energy is within 1%. Its trip error (7.8% median) is slightly behind the other two, and it is the slowest at batch 1 |
| The RF didn't fail | **Doesn't hold.** It fails 5 of 9 checks. 85% of climbs cost less than the energy to lift the car (implied drivetrain efficiency 1.17, which is impossible above 1.0) |

**Why the RF looked fine.** It does fail, but it fails within bounds. A tree can only return
averages of training targets, so it never predicts anything more extreme than the data. It fails
0% of the absolute ceiling and floor checks. Since length only scales its rate, a link's
energy always grows in proportion to its length (see the link-length figure). Its failures are relational: it charges too little for a climb
compared with flat ground. Those barely move link RMSE, and they cancel over a trip. An MLP
extrapolates, so its failures show up as extreme values, which is what catches the eye in a
router. Your guess about extreme values is the right mechanism.

**Suggested revision of the story:** *"All the data-driven models break physical law. The RF does
it quietly, and its errors average out over a trip. The MLP is more accurate per link but
produces extreme, unphysical values on edges unlike its training data. Building physics into the
model's structure removes those and keeps most of the per-link gain. It needs one edge of
lookback, and costs more per call."* One caution: the physics has to be the simulator's physics.
The first version assumed one drivetrain efficiency, which FASTSim does not have, and it
overcharged gentle hills until that was corrected.

## Figures

### On a real trip

![one held-out trip](../img/compass-trips.png)

One held-out trip of 8.9 miles: the cumulative energy, with the elevation profile below.

- **The RF ends the trip 0.03 kWh off, but is 0.46 kWh (23%) low at mile 5.** It under-predicts
  through the first five miles and makes it back on the long descent. A trip total hides this.
  Anything that needs the charge remaining partway, such as reaching a charger, sees it.
- **The MLPs stay within about 0.1 kWh of the truth the whole way** (0.09 to 0.12 at worst). The
  clamped MLP is the same as the MLP on this trip.

This trip was picked to show that effect, so it is the clearest case, not a typical one. The rule:
among held-out trips of 8 to 45 miles, the one where the RF's worst mid-trip error most exceeds
either MLP's while its end-of-trip error stays small, as a share of the trip's energy. Across all
3,063 held-out trips the same pattern is milder: the median worst mid-trip error is 0.13 kWh for
the RF, 0.08 for the MLP and 0.08 for the physics-bounded MLP.

### A climb as the link gets longer

![a 4% climb by link length](../img/compass-physics.png)

A 4% climb at 35 mph, priced for links from 0.01 to 5 miles. Training links stop at 0.5 mi, and
a road network has longer edges. The pink region is physically impossible: less energy than it
takes to lift the car up the grade.

- **RF:** its rate does not depend on length at all, so it stays out of the pink region.
- **MLP:** falls into the pink region past 0.7 mi and reaches zero by 2 mi.
- **Physics-bounded MLP:** settles toward road load plus gravity. It can't go below the line, by
  construction.

One related result is not in the figure: on a 0.25 mi link, the MLP charges only 60% of the lift
energy for gentle climbs, and the RF sits just under 100% across all grades. The full 9-check
breakdown per model is in [results/physics.json](results/physics.json).

### In a route search

![least-energy choice between a hill road and a valley road](../img/compass-route-search.png)

A small test that prices links the way Compass does: one edge at a time during the search, given
the edge it arrived from. Two towns are joined by two roads of the same length (6.6 miles),
driven at the same speed in 0.3-mile links. The hill road climbs over a long 450 ft hill, never
steeper than 3.6%. The valley road stays within 31 ft of level. The only difference between
them is the hill.

The truth is FASTSim (stock 2017 Bolt). Its steady energy rate is tabulated by speed and grade
and used to price both roads.

**At 20 mph the RF and the MLP both take the hill road, which uses 17.5% more energy**
(0.79 kWh against 0.67). The physics-bounded MLP takes the valley road.

| hill road against valley road | FASTSim | Random forest | MLP | Physics-bounded MLP |
| --- | --- | --- | --- | --- |
| 20 mph (the figure) | **+17.5%** | −4.1% | −7.8% | +17.1% |
| 35 mph | **+5.1%** | +8.6% | −0.3% | +7.0% |
| 50 mph | **+0.4%** | −2.1% | −6.5% | +3.2% |
| 65 mph | **−0.8%** | +0.2% | +1.0% | +0.7% |

A model takes the hill road when its number is below zero.

- **The RF and the MLP think the hill is free or better.** At 20 mph they expect the hill road to
  save 4% and 8%. The MLP also takes it at 35 mph (5.1% worse) and both take it at 50 mph (0.4%
  worse).
- **The physics-bounded MLP prices the hill almost exactly** at 20 mph (+17.1% against +17.5%) and
  takes the valley road at every speed.
- **At 65 mph the hill road is slightly better** (0.8%), the gentle-hill effect described below.
  All three models take the valley road there, so all three are 0.8% off.
- **The hill matters less as speed rises** because road load grows and the climb is a smaller
  share of the energy.

**The bottom row is each model's own view** of the two roads (solid: hill, dashed: valley). The RF
and the MLP have the valley road ending above the hill road. None of the three matches
FASTSim's level on the valley road (0.67 kWh): the RF says 0.96, the MLP 0.88 and the
physics-bounded MLP 0.43. Steady 20 mph cruising is unlike their stop-and-go training links at
that speed (see the caveats). The route choice depends on the gap between the two roads, which
the physics-bounded MLP gets right (+0.08 kWh against FASTSim's +0.12) and the others get
wrong in sign.

**How robust is the RF's choice?** Not very. Across 18 variants of this hill (350–550 ft, three
lengths, two link lengths) at 20 mph, the MLP took the hill road in all 18, the RF in 3, and the
physics-bounded MLP in none. The RF's view of the hill swings between −4% and +16% from one
variant to the next, where the truth moves smoothly from +12% to +24%. The hill here is one where
the RF gets it wrong.

**Check on the table.** Driving both roads in FASTSim at 1 Hz agrees with the table within 0.2%.

**Gentle hills can cost less than flat.** The session's physics checks assumed a hill route can never cost less
than a flat one, and FASTSim disagrees on gentle grades. The routes need the same work at the
wheels; the saving is in conversion losses. FASTSim's motor is less efficient at light load (0.92
at the 16 kW a flat 65 mph cruise needs, 0.94 at the 32 kW of a 3% climb), so doing the work on
the climb and nearly coasting down wastes less. Rerunning FASTSim with a constant motor
efficiency removes the effect (hill minus flat goes from −10 Wh to 0 on a 3% hill at 65 mph).
Whether a real Bolt does this is a separate question: FASTSim's motor map is a generic curve,
not a measured one.

The 28-case hill test (2 miles up and over against 2 miles flat) says the same thing. Driven in
FASTSim, the hill is cheaper than flat in 12 of the 28 cases, all at 4% grade or less, by up to
14 Wh.

| hill minus flat, error against FASTSim (RMSE) | Random forest | MLP | Clamped MLP | Physics-bounded MLP |
| --- | --- | --- | --- | --- |
| grades up to 3% (16 cases) | 24 Wh | **5 Wh** | **5 Wh** | 10 Wh |
| grades 4–8% (12 cases) | 52 Wh | 45 Wh | 44 Wh | **16 Wh** |
| all 28 | 39 Wh | 30 Wh | 29 Wh | **13 Wh** |

The physics-bounded MLP is the closest overall and on steep hills. On gentle hills the plain MLP
is still closer: the physics-bounded MLP overcharges them by 6 Wh on average and never prices
one below flat, where FASTSim does in 12 cases. Before its structure was corrected (variant
`pbr`) its errors were 26, 30 and 27 Wh.

Caveats:

- **The network is synthetic and the hill was picked** so that both the RF and the MLP take it (see
  the robustness note above). With roads of different lengths the stakes are smaller: in a
  three-road version over a ridge (6.1 to 7.6 miles), the wrong road cost 7–10% at worst.
- **Steady cruising is unlike the training data at low speed.** On flat road at 65 mph all three
  models agree with FASTSim within 2.5%, but at 20 mph the RF is 41% high and at 35 mph the MLP
  is 30% low, because their low-speed training links are stop-and-go. Real low-speed routes
  would be stop-and-go too, so this test may overstate the low-speed failures.
- **The FASTSim setup** is the stock 2017 Bolt from FASTSim 2.1.5; the exact settings behind the
  training data were not checked against it. Turns cost nothing.
- A test on a real network in Compass is still to do.

Numbers are in [results/route_search.json](results/route_search.json) and
[results/route_fastsim.json](results/route_fastsim.json).

## The physics checks

The session's checker treats the drivetrain as having one efficiency, its peak (0.917 battery to
wheel). The simulator's motor actually runs from 0.84 efficient at light load to 0.95 at its
best. To find which checks that breaks, FASTSim itself was run through them as if it were a
model (steady speed and grade, stock 2017 Bolt). A check the simulator fails is not a law.

| check | says | FASTSim, original | verdict |
| --- | --- | --- | --- |
| finite | no NaN or infinite values | passes | keep |
| flat energy positive | level ground costs energy | passes | keep |
| monotone in grade | climb ≥ flat ≥ descent | passes | keep |
| round trip | hill + return ≥ flat, twice over | **fails 31%** | **revised** |
| energy grows with distance | more road costs at least half its road load | passes | keep |
| climb floor | a climb costs at least the lift energy | passes | keep |
| regen ceiling | a descent saves no more than the hill holds | **fails 30%** | **revised** |
| absolute ceiling | no more than the link could demand | passes, on its allowances | **revised** |
| absolute floor | no more returned than the link holds | passes | keep |

The three revisions:

- **Round trip.** A hill and its return need the same work at the wheels as flat ground, or more
  if the descent brakes. The hill can still cost less at the battery, because the climb does
  that work at a better efficiency than a light flat cruise. The most it can save is the gap
  between the worst and best efficiency. New rule: hill + return ≥ 88% of the flat pair
  (0.811 / 0.917).
- **Regen ceiling.** A descent also sheds the efficiency penalty the flat cruise was paying. The
  ceiling on what a descent saves is raised by road load × (1/0.811 − 1/0.917).
- **Absolute ceiling.** The most a link can demand is its work at the worst efficiency, not the
  best. It now divides by 0.811.

The six kept checks hold for any efficiency curve, provided drivetrain losses do not fall as
load rises.

With the revised set, FASTSim passes all nine. The models' counts did not change (RF 5 / 5,
MLP 6 / 7, physics-bounded MLP 0 / 0), because their failures are mostly on other checks. On the
28-case hill test, the RF goes below the 88% floor in 2 cases and the MLP in none.

Limits of this review:

- **The round-trip floor is loose.** The worst FASTSim case found saves 2.5%; the rule allows 12%.
  It is a bound from the efficiency range, not from the efficiency curve. A tighter rule would
  need the curve itself in the checker.
- **FASTSim version.** The run used FASTSim 2.1.5's stock 2017 Bolt. The training data came from
  a FASTSim 3 vehicle file whose motor curve has the same 0.84 to 0.95 range, but the two were not
  compared point by point.
- **Steady driving only.** The sweep describes links at constant speed. Real links mix
  acceleration and braking, which the two allowances in the session's checker still cover.
- **The model was rebuilt to these checks** (variant `pbl`, below). It passes all nine revised
  checks and, by design, fails two of the session's originals.

Numbers are in [results/physics_fastsim.json](results/physics_fastsim.json).

## The physics-bounded model under Compass rules

The session's model (`2b5c37e`) reads two links back and two ahead, so it cannot run in Compass
as is. Cutting it down took several steps, and each step was tested:

| variant | change | link RMSE | median trip error | checks failed, start / mid-route |
| --- | --- | --- | --- | --- |
| `pb` | drop every `next_*` and `prev2_*` input; regen gated on energy released *entering* the link | 0.0071 | 11.8% | 0 / **3** |
| `pbs` | also drop `prev_grade_percent` and `prev_miles` | 0.0076 | 12.1% | 0 / 0 |
| `pbw` | regen may use all of the entry kinetic energy when the link is entered decelerating | 0.0076 | 12.2% | 0 / 0 |
| `pbe` | regen cap raised from η·3·ke(avg speed) to η·ke(entry speed) where larger | 0.0075 | 11.7% | 0 / 0 |
| `pbr` | regen credit grows with link length; loss weighted by link length | 0.0073 | 8.0% | 0 / 0 |
| **`pbl`** (shown above) | drivetrain efficiency ranges from 0.811 to 0.917 instead of sitting at its peak | 0.0073 | 7.8% | 0 / 0 |

What these show:

1. **The guarantee holds per link, for fixed inputs, not along a route.** The structure keeps the
   network from seeing the link's own grade and length. Mid-route, though, `prev_grade_percent`
   and `prev_miles` usually *equal* the link's own grade and length. That lets the heads vary with
   them, and `pb` then fails 3 checks by small amounts (largest miss 0.003 GGE, on a 2-mile link). The
   session never tested this because its sweep only scored single-link trips. Removing those two
   inputs restores the guarantee, at a cost of +7% link RMSE.
2. **The low-speed bias came from the shape of the regen term, not from missing lookahead.**
   Through `pbe` the model was 3.6% high on total energy and 20% high below 30 mph. A residual
   breakdown of `pbe` showed:
   - Nearly all of it (+3.4% of total energy) sat on links entered more than 5 mph faster than
     they are driven, i.e. braking links.
   - On those links the model was too low on links under 0.02 mi and too high from 0.02 to 0.2 mi.
   - The training set showed the same bias (+2.9%), so it was a fit problem, not overfitting.

   The cause: the regen credit was a fixed amount of energy per link, so as a rate it went as
   1/length. The network can't see the link's length (by design), so it couldn't bend that
   curve. Plain MSE on the rate then fit the many very short links, where the rates are
   largest, and under-credited the longer ones. `pbr` fixes the shape: the credit grows with
   length toward its cap, 1 − w·exp(−d/scale), the same form the acceleration term already
   had. A short link collects only part of the braking energy.

   | | total bias | bias below 30 mph |
   | --- | --- | --- |
   | `pbe` | +3.6% | +20% |
   | `pbe` + length-weighted loss only | +3.6% | +17% |
   | `pbe` + regen growth only | +0.6% | +2.9% |
   | **`pbr`**: both | +0.6% | +0.8% |

   The regen term is zero unless the link is entered faster than it is driven, and it stays
   capped by the entry kinetic energy, so the physics guarantees are untouched (still 0 / 0).
   Each row is one training run with one seed.
3. **Efficiency that varies with load.** Through `pbr` the structure held the drivetrain at its
   peak efficiency, so a descent could save at most 0.917 of its potential energy. In FASTSim a
   gentle descent saves *more* than its potential energy: the motor stops delivering that work
   and stops losing energy on it. `pbl` splits the descent in two. Up to the grade where gravity
   carries the whole road load, the saving can be the potential energy plus the losses the flat
   cruise was paying. Beyond it, the rest comes back through regen at 0.917 at best. The flat
   and climb ceilings also use the worst efficiency (0.811). Against FASTSim on the 28 hill
   cases, the error fell from 27 Wh to 13 Wh, with link error unchanged and trip error slightly
   better (0.145 to 0.139 kWh RMSE). One seed.
4. **Batch-1 speed.** The model has half the MLP's parameters but is 3.7× slower
   per call, so the time is probably in the roughly 50 small float64 operations of the structural
   algebra rather than in the network. That has not been profiled. Doing the algebra in float32,
   or as a lookup on speed, is the obvious thing to try.

`pbl` is not an agent result. It is a hand port of the session's construction, tuned by hand. A session run under these rules might do better.

## Is this method new? Literature context

**It's a known technique applied in a new place, not a new method.** Each part has precedent:

- **Fitting the coefficients of the vehicle-dynamics equation from data** is established EV
  practice. De Cauwer, Van Mierlo & Coosemans (2015), *Energies* 8(8):8573,
  doi:10.3390/en8088573, fit them with linear regression. Fiori, Ahn & Rakha (2016), *Applied
  Energy*, doi:10.1016/j.apenergy.2016.01.097, is the standard white-box power model with
  explicit regen efficiency.
- **Coefficients that vary with covariates** form a *varying-coefficient model*: Hastie &
  Tibshirani (1993), *JRSS-B*, doi:10.1111/j.2517-6161.1993.tb01939.x. Here a small MLP supplies
  the varying coefficients.
- **A network that outputs physical parameters for a fixed physics layer.** The closest prior
  work found is EV-PINO: Lim et al. (2025), arXiv:2508.12602. It predicts drag, rolling
  resistance, mass and motor/regen efficiencies, a physics module turns them into battery power,
  and it uses no physics penalty loss. It works per time step, not per road link, and we could
  not confirm whether its parameters are bounded. Eco-PiNN (Li et al. 2023, arXiv:2301.05739)
  estimates path energy for eco-routing, but enforces physics with a soft loss term.
- **Hard constraints versus soft penalties.** Physics-informed neural networks (Raissi et al.
  2019, *J. Comput. Phys.*, doi:10.1016/j.jcp.2018.10.045) and physics-guided networks (Daw et al.
  2017, arXiv:1710.11431) add physics as a loss term, which gives no guarantee. HardNet (Min &
  Azizan 2024, arXiv:2410.10807) argues for hard constraints because penalties give "no guarantee
  of constraint satisfaction, especially on inputs far from the training distribution". That is
  the link-length figure above. Monotonic networks (Sill 1997, NIPS) and deep lattice networks (You et al.
  2017, arXiv:1709.06680) enforce shape constraints through the architecture. Willard et al.
  (2022), *ACM Computing Surveys*, doi:10.1145/3514228, survey the whole family.
- **Why routing cares.** Åkerblom, Chen & Haghir Chehreghani (2020, arXiv:2003.01416) note that
  Dijkstra needs non-negative weights, and that energy conservation rules out negative cycles for
  true energies but not for learned ones. They clip weights at zero. EV routing with regen edges
  (Sachenbacher et al. 2011, AAAI, doi:10.1609/aaai.v25i1.7803; Eisner, Funke & Storandt 2011,
  AAAI, doi:10.1609/aaai.v25i1.7991) relies on energies that are physically consistent.

**What we found no prior example of:** a link-level energy model for routing where grade and
length enter only through the closed-form physics and every coefficient is squashed into an
interval derived from the vehicle's constants. That makes climb ≥ potential energy, monotone
grade, hill round trip ≥ flat, and no net energy on flat ground true for any weights. We also
found no published measurement of an ML energy model misbehaving inside a routing engine. The
route search here is a small one. Phrase this as "we found no prior example", not
"novel".

The [RouteE paper](https://doi.org/10.4271/2020-01-0939) (Holden, Reinicke & Cappellucci 2020,
SAE 2020-01-0939) describes the RF baseline.

The search was done with web search on 2026-12-03. Fiori 2016, Genikomsakis & Mitrentsis 2016 and
Wu et al. 2015 were checked only by metadata. The Artmeier et al. (2010) EV shortest-path paper
could not be opened, so it isn't cited above.

## Method notes

- **Split.** 20% of *journeys* held out (seed 42), not rows. The sessions used a row split, so
  their reported numbers are not comparable to these. A row split also leaves 80% of every
  "held-out" trip in training.
- **Physics checks.** [`physics_checks.py`](physics_checks.py): the session's
  [`physics.py`](../physics-bounded/physics.py) with three checks corrected, as described under
  [The physics checks](#the-physics-checks). The session's file is not edited.
  `results/physics.json` also records each model's count against the session's original checks.
  The checks are run two ways:
  - **start:** each sweep link is its own trip with no previous link. This is the session's
    convention.
  - **mid-route:** each sweep link is preceded by an identical link, which is what most edges in
    a route search look like.
- **MLP geometry on the sweep.** The sweep has no geometry, so a straight two-vertex
  link is assumed. A sensitivity run holding `vertices_per_mile` at its training median fails 6
  and 8 checks instead of 6 and 7, so the MLP's failures are not an artifact of that
  input.
- **Hill route.** 10 links of 0.1 mi up at +g, then 10 down at −g, against 20 flat links, scored
  in order so each model sees its usual previous-link inputs.

## Reproduce

Needs the dataset (see [data/README.md](../../../data/README.md)) reachable through
`../physics-bounded/data`, or set `ROUTEE_BEV_DATA`. Training uses the GPU if present: about an
hour and a quarter for all eight models on a P100.

```bash
cd studies/physics-bounded/compass
pixi run python train.py          # -> models/ (not committed)
pixi run python evaluate.py       # -> results/*.json, results/predictions.parquet
pixi run python plots.py          # -> ../img/compass-*.png
```

The route search and the check of the physics checks need FASTSim 2, which has no build for this folder's Python, so it runs
in its own environment (Python 3.12 or older):

```bash
pip install fastsim==2.1.5
python route_fastsim.py           # -> results/route_fastsim.json
python physics_fastsim.py         # -> results/physics_fastsim.json
pixi run python route_search.py   # -> results/route_search.json, ../img/compass-route-search.png
```

| file | |
| --- | --- |
| `common.py` | data, journey split, each model's own input features, physical bounds |
| `models.py` | the RF, the MLP (`DomainGuidedMLP`), the clamped MLP, and the physics-bounded variants |
| `train.py`, `evaluate.py`, `plots.py` | as above |
| `results/accuracy.json` | link, regen-link and trip errors |
| `physics_checks.py` | the session's nine checks with three corrected |
| `physics_fastsim.py` | runs FASTSim itself through both sets of checks |
| `results/physics.json` | all 9 checks per model, both conventions, inside and beyond the training range |
| `results/physics_fastsim.json` | FASTSim's result on the original and revised checks |
| `results/hill_route.json` | hill-minus-flat energy for every speed and grade |
| `results/inference.json` | ONNX size, parameter count, µs per link |
| `route_search.py` | least-energy choice between a hill road and a valley road, priced edge by edge by each model |
| `results/route_search.json` | each model's chosen route and its energy by FASTSim, at four speeds |
| `route_fastsim.py` | FASTSim's energy rate by speed and grade, and the 28 hill cases |
| `results/route_fastsim.json` | that table, and FASTSim's energy for each hill case |
