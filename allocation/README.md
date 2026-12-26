# SMARTMOVE AI — OR-Tools Bus Allocation

This folder contains the OR-Tools CP-SAT allocation component. It recommends how a
limited planning fleet could be distributed across selected routes in each hourly
time slot. It is a **decision-support model**, not a live dispatch, GPS-tracking, or
vehicle-control system.

## 1. Project layout

The ZIP contains the `allocation/` folder only. Keep it inside the SMARTMOVE project:

```text
SMARTMOVE/
  allocation/
    __init__.py
    bus_allocation.py
    bus_requirement_estimation.py
    config.py
    data_loader.py
    README.md
    tests/
      __init__.py
      test_fairness_model.py
  data/
    selected_routes.csv
    trip_summary_clean.csv
    model_predictions.csv   # generated/maintained by the ML workflow
  outputs/
  requirements.txt
```

The data files are not included in this ZIP. The current configuration expects
`selected_routes.csv` and `trip_summary_clean.csv` under `SMARTMOVE/data/`.
The public `run_allocation()` function accepts a prepared route-hour demand DataFrame.

## 2. Current project assumptions

These are planning assumptions, not verified official TGSRTC fleet/capacity facts:

- Selected routes: `1`, `10H`, `219I`, `272G`, `5K`, `26M`, `3`, `20P`, `25S`.
- Shared fleet: 20 buses available to all selected routes in each hour.
- Nominal passenger capacity: 50 passengers per bus per hourly slot.
- `trips_per_bus_per_slot=1.0`: each bus is counted once per hour; no second trip is inferred.
- Timetable minimum enforcement is disabled by default.
- A route's maximum hourly allocation is bounded by the shared fleet size.
- A bus is not tracked continuously between hours or assigned to a vehicle block.

The fleet constraint is applied independently to each hour:
`sum(allocated_buses across the demand rows in hour t) <= fleet_size`.

## 3. Fairness model — four lexicographic stages

The previous model minimised total unmet passengers first. When every additional bus
could carry the same 50 passengers, many allocations had the same unmet total. The
solver could therefore concentrate buses on one route. A simple one-bus-per-route
coverage bonus fixed zero-bus routes but did not distribute the remaining buses fairly.

The updated model uses **per-hour max-min service fairness** and sequential objectives.
It does not combine unrelated priorities using arbitrary large penalty weights.

For a route-hour row:

- Demand `D` = predicted passengers.
- Allocated capacity `C` = allocated buses × effective passengers per bus in that slot.
- Served passengers = `min(D, C)`.
- Unmet passengers = `D - served`.
- Service percentage = `100 × served / D` for positive demand.

For each hour, CP-SAT performs:

1. **Maximise the minimum service percentage.** Among route-hour rows with positive
   demand in that hour, raise the least-served percentage as high as the fleet permits.
2. **Preserve that best minimum percentage, then maximise total passengers served.**
   This is equivalent to minimising total unmet passengers without sacrificing the
   fairness floor found in Stage 1.
3. **Preserve the first two optima, then maximise the sum of route-hour service
   percentages.** This is a tie-breaker for allocations that serve the same total
   number of passengers while meeting the same minimum service level.
4. **Preserve the previous optima and minimise buses used.**

The fairness percentage is represented with integer CP-SAT variables using
`service_ratio_scale=1000` by default. A scale of 1000 gives 0.1-percentage-point
increments. The model uses integer inequalities, not floating-point decision
variables or constraints.

### What this fairness objective does — and does not do

- It prevents one active route-hour from being left with a much lower service
  percentage when a fairer allocation is feasible.
- It is applied separately in each hour. A quiet hour cannot trade its fairness
  against a busy hour.
- It does not guarantee identical bus counts; routes have different demand.
- It does not mean every route will have the same number of passengers served.
- The second stage protects total passengers served after the best fairness floor
  is fixed.
- The third stage is a tie-breaker based on the sum of service percentages; it is
  not a full Nash-bargaining or logarithmic proportional-fairness model.
- The model requires each stage to be proven `OPTIMAL`. If the time limit only
  finds a feasible, unproven solution, it raises an error rather than presenting
  an unproven fairness result as optimal.

## 4. Input data and ML integration

The public interface is:

```python
from allocation.bus_allocation import run_allocation

results, info = run_allocation(route_hour_demand_dataframe)
```

The DataFrame must contain:

- `route_short_name`
- `time_slot` (or `hour`)
- `predicted_passengers`

The `run_allocation()` function also loads the selected-route and trip-schedule
files from `SMARTMOVE/data/` unless the trips DataFrame is supplied directly.

### Preparing demand from model_predictions.csv

The stop-level prediction file may contain fields such as:

- `route_short_name`
- `route_id`
- `stop_id`
- `hour`
- `pred_random_forest`
- `pred_linear_regression`
- `passengers_SIMULATED`

For the Random Forest workflow, select `pred_random_forest` and aggregate it to
one row per `route_short_name` and `hour`, renaming the prediction column to
`predicted_passengers`. Do **not** use `passengers_SIMULATED` as the final ML
allocation input. That column is simulated reference data for evaluation only.

Example aggregation:

```python
import pandas as pd

stop_predictions = pd.read_csv("data/model_predictions.csv")
route_hour_demand = (
    stop_predictions
    .groupby(["route_short_name", "hour"], as_index=False)["pred_random_forest"]
    .sum()
    .rename(columns={
        "hour": "time_slot",
        "pred_random_forest": "predicted_passengers"
    })
)

results, info = run_allocation(route_hour_demand)
```

**Data interpretation warning:** summing stop-level predictions produces a route-hour
passenger-activity total under the chosen aggregation. It does not automatically
represent simultaneous onboard occupancy. Shared stops, repeated route variants,
boarding/alighting, trip timing, and passenger movement can affect interpretation.
The current 50-passenger-per-bus-per-hour capacity assumption is therefore a simplified
planning approximation, not a validated occupancy simulation. The aggregation should
be reviewed against the dataset's exact meaning before making operational claims.

Missing route-hour rows are not automatically filled with zero. The optimizer works
with the route-hour rows supplied. Validate and document the coverage of the input
hours before interpreting absent rows.

## 5. Output fields

The results DataFrame retains the existing allocation fields and adds:

- `served_passengers`
- `service_percentage`

Other fields:

- `allocated_buses`
- `bus_capacity`
- `allocated_capacity`
- `unmet_passengers`
- `load_ratio` = predicted passengers / allocated capacity
- `overcrowding_status`
- `scheduled_buses_required`
- `trips_per_bus`

The `info` dictionary reports solver status, fleet size, total bus slots used,
total predicted passengers, total served passengers, total unmet passengers,
overall service percentage, minimum route-hour service percentage, fairness
method, integer scale, and solve time.

`overall_service_percentage` is total served passengers divided by total predicted
passengers. `minimum_route_hour_service_percentage` is the lowest served-demand
percentage among positive-demand route-hour rows. These are different metrics.

## 6. Run in Google Colab

From a notebook whose working directory contains `SMARTMOVE/`:

```python
import sys
sys.path.insert(0, "/content/SMARTMOVE")

from allocation.bus_allocation import run_allocation
```

Make sure the project dependencies are installed (including `ortools`, `pandas`,
and `numpy`) and the data files are in `/content/SMARTMOVE/data/`.

After changing the module in an already-running notebook:

```python
import importlib
import allocation.bus_allocation as ba

importlib.reload(ba)
run_allocation = ba.run_allocation
```

## 7. Run automated tests

From the SMARTMOVE project root:

```bash
python -m pytest allocation/tests -v
```

The included tests cover a small hand-checkable max-min example, the shared fleet
limit, zero-demand routes, enabled timetable minimums, and infeasible timetable
minimums. They require OR-Tools, pandas, numpy, and pytest.

## 8. Important limitations

1. The fleet size of 20 and passenger capacity of 50 are project assumptions.
2. The model allocates independently per hour; it does not maintain bus identity or
   continuity from one hour to the next.
3. `trips_per_bus_per_slot=1.0` is a simplifying assumption, not a schedule-derived
   guarantee that every bus completes exactly one trip in an hour.
4. Route-hour totals aggregated from stop-level predictions are not necessarily
   simultaneous onboard passenger counts.
5. The timetable overlap estimate depends on an assumed 10-minute turnaround and
   the trip data's interpretation.
6. This is a planning/decision-support recommendation. It must not be presented as
   live dispatch, live occupancy, or operationally validated fleet scheduling.
