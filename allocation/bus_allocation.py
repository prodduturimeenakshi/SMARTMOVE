"""
bus_allocation.py - SMARTMOVE AI route-hour bus allocation using Google OR-Tools CP-SAT.

Fairness model (lexicographic optimisation):
  1. For each hour, maximise the minimum served-demand percentage across routes
     with positive predicted demand (max-min fairness).
  2. Preserve that best hourly fairness level and maximise total passengers served.
  3. Preserve total passengers served and maximise the sum of route-hour service
     percentages as a tie-breaker.
  4. Preserve the previous optima and minimise the number of bus slots used.

The fleet is shared across all routes in each hour. The model is a planning
recommendation, not live dispatch or vehicle tracking.
"""

import argparse
import logging
import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

from . import config, data_loader
from .config import AllocationParams
from .bus_requirement_estimation import estimate_bus_requirements, estimate_hourly_requirements

log = logging.getLogger(__name__)

# Column names the ML teammate must provide (time_slot may also be called "hour")
DEMAND_COLUMNS = ["route_short_name", "time_slot", "predicted_passengers"]
RESULT_COLUMNS = ["route_short_name", "time_slot", "predicted_passengers", "allocated_buses",
                  "bus_capacity", "allocated_capacity", "served_passengers", "unmet_passengers",
                  "service_percentage", "load_ratio", "overcrowding_status",
                  "scheduled_buses_required", "trips_per_bus"]


# ------------------------------------------------------------------------------------
# 1. Input validation  (the "integration interface" for the ML model)
# ------------------------------------------------------------------------------------
def validate_demand(demand: pd.DataFrame, routes, require_all_routes: bool = True) -> pd.DataFrame:
    """
    Check the ML output and return a clean copy with integer hours and integer passengers.

    Expected columns: route_short_name, time_slot (or hour), predicted_passengers.
    Raises ValueError with a readable message for anything unusable.
    """
    if demand is None or len(demand) == 0:
        raise ValueError("Demand table is empty")
    df = demand.copy()
    if "time_slot" not in df.columns and "hour" in df.columns:
        df = df.rename(columns={"hour": "time_slot"})
    missing = [c for c in DEMAND_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Demand table is missing columns: {missing} (needs {DEMAND_COLUMNS})")

    df["route_short_name"] = df["route_short_name"].fillna("").astype(str).str.strip()
    if (df["route_short_name"] == "").any():
        raise ValueError("Demand contains empty route names")
    unknown = sorted(set(df["route_short_name"]) - set(routes))
    if unknown:
        raise ValueError(f"Demand contains routes that are not selected routes: {unknown}")
    if require_all_routes:
        absent = sorted(set(routes) - set(df["route_short_name"]))
        if absent:
            raise ValueError(f"Demand has no rows for selected routes: {absent}")

    for col in ["time_slot", "predicted_passengers"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' has missing or non-numeric values")
    if (df["predicted_passengers"] < 0).any():
        raise ValueError("predicted_passengers contains negative values")
    if not np.isfinite(df["predicted_passengers"]).all() or not np.isfinite(df["time_slot"]).all():
        raise ValueError("Demand contains infinite values")
    if ((df["time_slot"] % 1 != 0) | (df["time_slot"] < 0) | (df["time_slot"] > 23)).any():
        raise ValueError("time_slot must be a whole clock hour from 0 to 23")
    df["time_slot"] = df["time_slot"].astype(int)
    if df.duplicated(["route_short_name", "time_slot"]).any():
        raise ValueError("Demand has more than one row for the same route and time slot")

    # CP-SAT works with whole numbers. Round UP so we never under-count demand.
    df["predicted_passengers"] = np.ceil(df["predicted_passengers"]).astype(int)
    return df.reset_index(drop=True)


# ------------------------------------------------------------------------------------
# 2. Route-level inputs derived from the schedule
# ------------------------------------------------------------------------------------
def build_route_info(requirements: pd.DataFrame, params: AllocationParams) -> pd.DataFrame:
    """
    Per route: estimated minimum buses, max buses allowed (U) and passengers one bus can
    carry per slot (cap).
    """
    info = requirements[["route_short_name", "estimated_minimum_buses", "avg_trip_minutes"]].copy()
    # A route may receive any portion of the shared fleet. The per-hour
    # constraint below caps the sum across all routes at F.
    fleet = (int(params.fleet_size_override) if params.fleet_size_override is not None
             else int(info["estimated_minimum_buses"].sum()))
    if fleet <= 0:
        raise ValueError("Fleet size must be a positive integer")
    info["max_buses"] = fleet
    if params.trips_per_bus_per_slot is None:
        # a bus finishes one trip every (trip length + turnaround) minutes
        info["trips_per_bus"] = 60.0 / (info["avg_trip_minutes"] + params.turnaround_min)
    else:
        info["trips_per_bus"] = float(params.trips_per_bus_per_slot)
    info["capacity_per_bus_slot"] = np.floor(params.bus_capacity * info["trips_per_bus"]).astype(int)
    if (info["capacity_per_bus_slot"] <= 0).any():
        raise ValueError("Capacity per bus came out as 0 - check bus_capacity / trips_per_bus_per_slot")
    return info.set_index("route_short_name")


# ------------------------------------------------------------------------------------
# 3. The CP-SAT optimisation
# ------------------------------------------------------------------------------------
def solve_allocation(demand: pd.DataFrame, route_info: pd.DataFrame, hourly_sched: pd.DataFrame,
                     params: AllocationParams) -> Tuple[pd.DataFrame, Dict]:
    """
    Solve a lexicographic, per-hour max-min-fair allocation.

    Stage 1: maximise the minimum service fraction among positive-demand routes
             independently in each hour.
    Stage 2: while preserving that best minimum fraction, maximise total passengers
             served (equivalent to minimising total unmet passengers).
    Stage 3: while preserving Stage 2, maximise the sum of route-hour service fractions.
             This breaks ties in favour of a more balanced service distribution.
    Stage 4: preserve the previous optima and minimise buses used.

    Service fractions are represented as integers on [0, service_ratio_scale].
    No floating-point values are used inside the CP-SAT model.
    """
    fleet = (int(params.fleet_size_override)
             if params.fleet_size_override is not None
             else int(route_info["estimated_minimum_buses"].sum()))
    if fleet <= 0:
        raise ValueError("Fleet size must be a positive integer")

    scale = int(getattr(params, "service_ratio_scale", 1000))
    if scale <= 0:
        raise ValueError("service_ratio_scale must be a positive integer")

    sched = hourly_sched.set_index(["route_short_name", "hour"])["scheduled_buses_required"]

    lower = {}
    for r, t in zip(demand["route_short_name"], demand["time_slot"]):
        lower[(r, int(t))] = int(sched.get((r, int(t)), 0)) if params.enforce_schedule_minimum else 0

    for t, grp in demand.groupby("time_slot"):
        required = sum(lower[(r, int(t))] for r in grp["route_short_name"])
        if required > fleet:
            raise ValueError(
                f"Fleet of {fleet} buses cannot cover timetable minimum of {required} "
                f"buses in slot {t}. Increase fleet or disable timetable minimum enforcement."
            )

    model = cp_model.CpModel()
    x, served, unmet, route_fraction = {}, {}, {}, {}
    hour_fraction = {}

    for t, grp in demand.groupby("time_slot"):
        if (grp["predicted_passengers"] > 0).any():
            hour_fraction[int(t)] = model.NewIntVar(0, scale, f"minimum_service_hour_{int(t)}")

    for row in demand.itertuples(index=False):
        r = row.route_short_name
        t = int(row.time_slot)
        d = int(row.predicted_passengers)

        upper = max(int(route_info.loc[r, "max_buses"]), lower[(r, t)])
        x[(r, t)] = model.NewIntVar(lower[(r, t)], upper, f"buses_{r}_{t}")

        cap = int(route_info.loc[r, "capacity_per_bus_slot"])
        served[(r, t)] = model.NewIntVar(0, d, f"served_{r}_{t}")
        unmet[(r, t)] = model.NewIntVar(0, d, f"unmet_{r}_{t}")

        model.Add(served[(r, t)] <= cap * x[(r, t)])
        model.Add(served[(r, t)] + unmet[(r, t)] == d)

        if d > 0:
            model.Add(served[(r, t)] * scale >= hour_fraction[t] * d)
            route_fraction[(r, t)] = model.NewIntVar(0, scale, f"service_fraction_{r}_{t}")
            model.Add(route_fraction[(r, t)] * d <= served[(r, t)] * scale)

    for t, grp in demand.groupby("time_slot"):
        model.Add(sum(x[(r, int(t))] for r in grp["route_short_name"]) <= fleet)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(params.solver_time_limit_s)
    solver.parameters.num_workers = int(params.solver_workers)

    stage_solve_seconds = []

    def solve_stage(stage_name: str):
        status = solver.Solve(model)
        stage_solve_seconds.append(round(solver.WallTime(), 3))
        if status == cp_model.INFEASIBLE:
            raise RuntimeError(f"CP-SAT allocation is infeasible during {stage_name}.")
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(
                f"CP-SAT could not find a solution during {stage_name}: {solver.StatusName(status)}"
            )
        if status != cp_model.OPTIMAL:
            raise RuntimeError(
                f"CP-SAT found a feasible but NOT proven-optimal solution during {stage_name}. "
                "Increase solver_time_limit_s before relying on fairness results."
            )
        return status

    if hour_fraction:
        model.Maximize(sum(hour_fraction.values()))
        solve_stage("Stage 1 (max-min fairness)")
        best_hour_fairness = {t: solver.Value(v) for t, v in hour_fraction.items()}
        for t, value in best_hour_fairness.items():
            model.Add(hour_fraction[t] == value)
    else:
        best_hour_fairness = {}

    total_served = sum(served.values())
    model.Maximize(total_served)
    solve_stage("Stage 2 (maximum passengers served)")
    best_total_served = sum(solver.Value(v) for v in served.values())
    model.Add(total_served == best_total_served)

    total_fraction = sum(route_fraction.values()) if route_fraction else 0
    if route_fraction:
        model.Maximize(total_fraction)
        solve_stage("Stage 3 (service-percentage tie-break)")
        best_total_fraction = sum(solver.Value(v) for v in route_fraction.values())
        model.Add(total_fraction == best_total_fraction)
    else:
        best_total_fraction = 0

    model.Minimize(sum(x.values()))
    final_status = solve_stage("Stage 4 (minimise bus use)")

    out = demand[["route_short_name", "time_slot", "predicted_passengers"]].copy()
    out["allocated_buses"] = [
        solver.Value(x[(r, int(t))])
        for r, t in zip(out["route_short_name"], out["time_slot"])
    ]
    out["solver_served"] = [
        solver.Value(served[(r, int(t))])
        for r, t in zip(out["route_short_name"], out["time_slot"])
    ]
    out["solver_unmet"] = [
        solver.Value(unmet[(r, int(t))])
        for r, t in zip(out["route_short_name"], out["time_slot"])
    ]

    positive = out[out["predicted_passengers"] > 0]
    if len(positive):
        rates = positive["solver_served"] / positive["predicted_passengers"]
        minimum_service_percentage = round(float(rates.min() * 100), 2)
    else:
        minimum_service_percentage = 100.0

    total_demand = int(out["predicted_passengers"].sum())
    actual_served = int(out["solver_served"].sum())
    actual_unmet = int(out["solver_unmet"].sum())

    info = {
        "status": solver.StatusName(final_status),
        "fairness_method": "per-hour max-min service percentage, then lexicographic tie-breaks",
        "service_ratio_scale": scale,
        "minimum_route_hour_service_percentage": minimum_service_percentage,
        "total_predicted_passengers": total_demand,
        "total_passengers_served": actual_served,
        "overall_service_percentage": round(100 * actual_served / total_demand, 2)
            if total_demand else 100.0,
        "total_unmet_passengers": actual_unmet,
        "total_bus_slots_used": int(out["allocated_buses"].sum()),
        "fleet_size": fleet,
        "solve_seconds": round(sum(stage_solve_seconds), 3),
        "stage_solve_seconds": stage_solve_seconds,
        "stage_1_hourly_minimum_service_scaled": best_hour_fairness,
        "stage_2_total_served_optimum": best_total_served,
        "stage_3_service_fraction_tiebreak_optimum": best_total_fraction,
    }
    return out, info


# ------------------------------------------------------------------------------------
# 4. Post-processing: capacity, unmet demand, load ratio, status
# ------------------------------------------------------------------------------------
def classify_load(demand: int, capacity: int, near_threshold: float) -> Tuple[float, str]:
    """Return (load_ratio, status). Handles zero capacity without dividing by zero."""
    if capacity <= 0:
        return (math.inf, config.STATUS_OVER) if demand > 0 else (0.0, config.STATUS_OK)
    ratio = demand / capacity
    if ratio > 1.0:
        return ratio, config.STATUS_OVER
    if ratio >= near_threshold:
        return ratio, config.STATUS_NEAR
    return ratio, config.STATUS_OK


def finalise_results(raw: pd.DataFrame, route_info: pd.DataFrame, hourly_sched: pd.DataFrame,
                     params: AllocationParams) -> pd.DataFrame:
    """Compute output metrics independently and cross-check solver values."""
    df = raw.copy()
    cap_slot = df["route_short_name"].map(route_info["capacity_per_bus_slot"])
    df["bus_capacity"] = params.bus_capacity
    df["trips_per_bus"] = df["route_short_name"].map(route_info["trips_per_bus"]).round(2)
    df["allocated_capacity"] = df["allocated_buses"] * cap_slot
    df["served_passengers"] = np.minimum(df["predicted_passengers"], df["allocated_capacity"]).astype(int)
    df["unmet_passengers"] = df["predicted_passengers"] - df["served_passengers"]

    if not (df["unmet_passengers"] == df["solver_unmet"]).all():
        raise RuntimeError("Internal check failed: recomputed unmet demand differs from solver value")
    if not (df["served_passengers"] == df["solver_served"]).all():
        raise RuntimeError("Internal check failed: recomputed served passengers differ from solver value")

    df["service_percentage"] = np.where(
        df["predicted_passengers"] > 0,
        100 * df["served_passengers"] / df["predicted_passengers"],
        100.0
    ).round(2)

    ratios, statuses = zip(*[
        classify_load(d, c, params.near_capacity_threshold)
        for d, c in zip(df["predicted_passengers"], df["allocated_capacity"])
    ])
    df["load_ratio"] = np.round(ratios, 3)
    df["overcrowding_status"] = statuses
    sched = hourly_sched.rename(columns={"hour": "time_slot"})
    df = df.merge(sched, on=["route_short_name", "time_slot"], how="left")
    df["scheduled_buses_required"] = df["scheduled_buses_required"].fillna(0).astype(int)
    return df[RESULT_COLUMNS].sort_values(["route_short_name", "time_slot"]).reset_index(drop=True)



def summarize_by_route(results: pd.DataFrame) -> pd.DataFrame:
    """Which routes have predicted demand above allocated capacity, and how often?"""
    g = results.groupby("route_short_name")
    out = pd.DataFrame({
        "slots": g.size(),
        "overcrowded_slots": g["overcrowding_status"].apply(lambda s: int((s == config.STATUS_OVER).sum())),
        "near_capacity_slots": g["overcrowding_status"].apply(lambda s: int((s == config.STATUS_NEAR).sum())),
        "total_unmet_passengers": g["unmet_passengers"].sum(),
        "max_load_ratio": g["load_ratio"].max(),
    })
    return out.sort_values("total_unmet_passengers", ascending=False).reset_index()


# ------------------------------------------------------------------------------------
# 5. ONE function for the ML teammate to call
# ------------------------------------------------------------------------------------
def run_allocation(demand: pd.DataFrame, params: Optional[AllocationParams] = None,
                   trips: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Dict]:
    """
    Main entry point.

        from allocation.bus_allocation import run_allocation
        results, info = run_allocation(ml_predictions_dataframe)

    demand : DataFrame with route_short_name, time_slot (or hour), predicted_passengers
    trips  : optional preloaded trip table (loaded from data/ when omitted)
    """
    params = params or AllocationParams()
    selected = data_loader.load_selected_routes()
    routes = selected["route_short_name"].tolist()
    clean_demand = validate_demand(demand, routes)
    if trips is None:
        trips = data_loader.load_trips(routes)
    requirements = estimate_bus_requirements(trips, params.turnaround_min)
    hourly = estimate_hourly_requirements(trips, params.turnaround_min)
    route_info = build_route_info(requirements, params)
    raw, info = solve_allocation(clean_demand, route_info, hourly, params)
    return finalise_results(raw, route_info, hourly, params), info


def main() -> None:
    """Command line: python -m allocation.bus_allocation --use-simulated-demand"""
    parser = argparse.ArgumentParser(description="SMARTMOVE AI - OR-Tools bus allocation")
    parser.add_argument("--demand", help="CSV with route_short_name, time_slot/hour, predicted_passengers")
    parser.add_argument("--use-simulated-demand", action="store_true",
                        help="use SIMULATED passengers from data/stop_hour_sim.csv (testing only)")
    parser.add_argument("--bus-capacity", type=int, default=None)
    parser.add_argument("--fleet", type=int, default=None, help="simulate a fleet size")
    parser.add_argument("--output", default=str(config.ALLOCATION_RESULTS_CSV))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    params = AllocationParams()
    if args.bus_capacity is not None:
        if args.bus_capacity <= 0:
            parser.error("--bus-capacity must be a positive integer")
        params.bus_capacity = args.bus_capacity
    if args.fleet is not None:
        if args.fleet <= 0:
            parser.error("--fleet must be a positive integer")
        params.fleet_size_override = args.fleet

    if args.demand:
        demand = pd.read_csv(args.demand, dtype={"route_short_name": str})
    elif args.use_simulated_demand:
        routes = data_loader.load_selected_routes()["route_short_name"].tolist()
        demand = data_loader.load_simulated_demand(routes)
        print("NOTE: demand below is SIMULATED, not real passenger counts and not ML predictions.")
    else:
        parser.error("give --demand FILE or --use-simulated-demand")

    results, info = run_allocation(demand, params)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"\nSolver: {info}")
    print("\nPer-route summary (routes where demand exceeds allocated capacity come first):")
    print(summarize_by_route(results).to_string(index=False))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
