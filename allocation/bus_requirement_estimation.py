"""
bus_requirement_estimation.py - Stage 2: how many buses does each route need, judging only
from the TIMETABLE?

IDEA (the "sweep" / maximum-overlap method)
  A bus is busy from the minute a trip starts until it finishes AND turns around.
  If at 10:20 there are 7 trips running at once, we need at least 7 different buses at 10:20.
  The busiest minute of the day therefore gives the MINIMUM number of buses the timetable needs:
        estimated_minimum_buses = maximum number of simultaneously busy trips.

HOW THE CODE DOES IT
  We keep an array with one cell per minute of the day (1440 cells). For every trip we add +1 to
  all minutes it keeps a bus busy. The biggest number in the array is the answer.

WHAT IS REAL AND WHAT IS ASSUMED
  REAL (from the data)   : trip start/end minutes, route names, route variants (route_id).
  ASSUMED (configurable) : turnaround time (no such column exists), duplicate handling.
  NOT KNOWN              : real fleet sizes, service calendar (weekday / Sunday), vehicle blocks.
"""
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from . import config, data_loader

log = logging.getLogger(__name__)
DAY = config.MINUTES_PER_DAY


# ------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------
def minute_to_hhmm(minute: int) -> str:
    """615 -> '10:15'. Values past midnight wrap around (1450 -> '00:10')."""
    minute = int(minute) % DAY
    return f"{minute // 60:02d}:{minute % 60:02d}"


def remove_duplicate_trips(trips: pd.DataFrame) -> pd.DataFrame:
    """
    Drop trips that are exact copies of another trip: same route variant (route_id), same start,
    same end, same number of stops, same distance - but a different trip_id.

    WHY: in the data 465 such groups exist (e.g. trip 41733222 and 41741285 on route 3, both
    10:40-11:40). Two buses leaving the same stop at the same minute on the same variant is very
    unlikely; these are almost certainly the SAME service stored once per service calendar
    (weekday / Saturday / Sunday). Counting them as simultaneous buses would double the answer.
    Trips with the same times but a DIFFERENT route_id are kept (opposite direction / other
    variant = a different physical bus).
    """
    key = ["route_id", "start_min", "end_min", "n_stops", "dist_km"]
    return trips.drop_duplicates(subset=key, keep="first").reset_index(drop=True)


# ------------------------------------------------------------------------------------
# Core maths
# ------------------------------------------------------------------------------------
def busy_buses_per_minute(trips: pd.DataFrame, turnaround_min: int) -> np.ndarray:
    """
    Return an array of length 1440: element m = number of buses that are busy at minute m.

    A trip keeps a bus busy during [start, end + turnaround).
    The timetable repeats every day, so a trip that runs past midnight is wrapped:
    minutes beyond 1440 are added to the START of the day (cyclic day).
    """
    busy = np.zeros(DAY, dtype=int)
    for start, end in zip(trips["start_min"], trips["end_min"]):
        s = int(np.floor(start))
        e = int(np.ceil(end)) + int(turnaround_min)      # first minute the bus is free again
        if e <= DAY:
            busy[s:e] += 1
        else:                                            # crosses midnight
            busy[s:DAY] += 1
            busy[0:e - DAY] += 1
    return busy


def summarise_route(trips: pd.DataFrame, turnaround_min: int) -> Dict:
    """Peak overlap, the time it first happens and the length of that first peak window."""
    busy = busy_buses_per_minute(trips, turnaround_min)
    max_overlap = int(busy.max())
    first_peak = int(np.argmax(busy))                    # first minute that reaches the maximum
    last = first_peak
    while last + 1 < DAY and busy[last + 1] == max_overlap:
        last += 1
    return {"maximum_overlap": max_overlap,
            "peak_time": minute_to_hhmm(first_peak),
            "peak_window": f"{minute_to_hhmm(first_peak)}-{minute_to_hhmm(last + 1)}"}


# ------------------------------------------------------------------------------------
# Public functions
# ------------------------------------------------------------------------------------
def estimate_bus_requirements(trips: pd.DataFrame, turnaround_min: int = 10,
                              remove_duplicates: bool = True) -> pd.DataFrame:
    """
    One row per route. Required columns first, extra explanatory columns after.

    total_trips          trips in the dataset for the route (matches selected_routes.csv)
    unique_trips_used    trips actually used after removing duplicate records
    maximum_overlap      most trips running together (incl. turnaround)
    estimated_minimum_buses = maximum_overlap  (a LOWER BOUND - see limitations)
    """
    rows = []
    for route, group in trips.groupby("route_short_name", sort=False):
        used = remove_duplicate_trips(group) if remove_duplicates else group
        info = summarise_route(used, turnaround_min)
        rows.append({
            "route_short_name": route,
            "total_trips": len(group),
            "peak_time": info["peak_time"],
            "maximum_overlap": info["maximum_overlap"],
            "estimated_minimum_buses": info["maximum_overlap"],
            "unique_trips_used": len(used),
            "duplicates_removed": len(group) - len(used),
            "peak_window": info["peak_window"],
            "avg_trip_minutes": round(float(used["duration_min"].mean()), 1),
            "turnaround_min_assumed": turnaround_min,
        })
    return pd.DataFrame(rows)


def estimate_hourly_requirements(trips: pd.DataFrame, turnaround_min: int = 10,
                                 remove_duplicates: bool = True) -> pd.DataFrame:
    """
    Timetable-required buses for each route and clock hour (0-23): the highest overlap reached
    inside that hour. The optimiser uses this as the minimum buses a route must keep running.
    """
    rows = []
    for route, group in trips.groupby("route_short_name", sort=False):
        used = remove_duplicate_trips(group) if remove_duplicates else group
        busy = busy_buses_per_minute(used, turnaround_min)
        for hour in range(24):
            rows.append({"route_short_name": route, "hour": hour,
                         "scheduled_buses_required": int(busy[hour * 60:(hour + 1) * 60].max())})
    return pd.DataFrame(rows)


def sensitivity_table(trips: pd.DataFrame) -> pd.DataFrame:
    """
    Show how much the answer depends on the two assumptions.
      pooled_turn0        : all variants share buses, no turnaround  (most optimistic)
      pooled_turn10       : our main estimate (default turnaround)
      pooled_turn10_with_duplicates : duplicates kept (upper-ish, if they were real buses)
      dedicated_by_route_id_turn10  : every route variant needs its own buses (pessimistic)
    """
    rows = []
    for route, group in trips.groupby("route_short_name", sort=False):
        uniq = remove_duplicate_trips(group)
        dedicated = sum(summarise_route(g, 10)["maximum_overlap"]
                        for _, g in uniq.groupby("route_id"))
        rows.append({
            "route_short_name": route,
            "pooled_turn0": summarise_route(uniq, 0)["maximum_overlap"],
            "pooled_turn10": summarise_route(uniq, 10)["maximum_overlap"],
            "pooled_turn10_with_duplicates": summarise_route(group, 10)["maximum_overlap"],
            "dedicated_by_route_id_turn10": dedicated,
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Command line: python -m allocation.bus_requirement_estimation"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    params = config.AllocationParams()
    selected = data_loader.load_selected_routes()
    routes = selected["route_short_name"].tolist()
    trips = data_loader.load_trips(routes)

    check = data_loader.verify_selected_routes(trips, selected)
    if not (check["trips_match"].all() and check["route_ids_match"].all()):
        log.warning("Trip counts differ from selected_routes.csv:\n%s", check)

    result = estimate_bus_requirements(trips, params.turnaround_min)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    result.to_csv(config.BUS_REQUIREMENTS_CSV, index=False)
    sensitivity_table(trips).to_csv(config.BUS_REQUIREMENTS_SENSITIVITY_CSV, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved: {config.BUS_REQUIREMENTS_CSV}\nSaved: {config.BUS_REQUIREMENTS_SENSITIVITY_CSV}")


if __name__ == "__main__":
    main()
