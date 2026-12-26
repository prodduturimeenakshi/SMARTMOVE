"""
data_loader.py - reads project CSV files and validates their structure and values.
"""
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

TRIP_REQUIRED_COLUMNS = ["trip_id", "route_id", "route_short_name", "start_min", "end_min",
                         "duration_min", "n_stops", "dist_km"]


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required data file not found: {path}. "
            "Place the project data files in SMARTMOVE/data/."
        )
    return pd.read_csv(path, **kwargs)


def load_selected_routes(path: Path = config.SELECTED_ROUTES_FILE) -> pd.DataFrame:
    """Load the nine selected routes, preserving route names as text."""
    df = _read_csv(path, dtype={"route_short_name": str})
    required = ["route_short_name", "n_trips", "n_route_ids"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    df["route_short_name"] = df["route_short_name"].fillna("").astype(str).str.strip()
    if (df["route_short_name"] == "").any():
        raise ValueError("selected_routes.csv contains an empty route_short_name")
    if df["route_short_name"].duplicated().any():
        raise ValueError("selected_routes.csv lists a route more than once")
    return df


def load_trips(routes: List[str], path: Path = config.TRIP_FILE) -> pd.DataFrame:
    df = _read_csv(path, dtype={"route_short_name": str, "route_id": str})
    missing_cols = [c for c in TRIP_REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{path.name} is missing required columns: {missing_cols}")
    df["route_short_name"] = df["route_short_name"].fillna("").astype(str).str.strip()
    df = df[df["route_short_name"].isin(routes)].copy()
    absent = sorted(set(routes) - set(df["route_short_name"]))
    if absent:
        raise ValueError(f"No trips found for selected routes: {absent}")
    for col in ["start_min", "end_min", "duration_min", "dist_km", "n_stops"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad = df[["start_min", "end_min"]].isna().any(axis=1)
    if bad.any():
        log.warning("Dropping %d trip rows with missing/invalid start or end time", int(bad.sum()))
        df = df[~bad]
    if (df["start_min"] < 0).any() or (df["end_min"] < df["start_min"]).any():
        raise ValueError("Trip times must be non-negative and end_min must be >= start_min")
    return df.reset_index(drop=True)


def verify_selected_routes(trips: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    counted = trips.groupby("route_short_name").agg(
        trips_in_trip_file=("trip_id", "nunique"), route_ids_in_trip_file=("route_id", "nunique"))
    out = selected.set_index("route_short_name")[["n_trips", "n_route_ids"]].join(counted)
    out["trips_match"] = out["n_trips"] == out["trips_in_trip_file"]
    out["route_ids_match"] = out["n_route_ids"] == out["route_ids_in_trip_file"]
    return out.reset_index()


def validate_demand(demand: pd.DataFrame, routes: List[str]) -> pd.DataFrame:
    """Validate ML/simulated demand schema: route_short_name,time_slot/hour,predicted_passengers."""
    if demand is None or demand.empty:
        raise ValueError("Demand table is empty")
    df = demand.copy()
    if "time_slot" not in df.columns and "hour" in df.columns:
        df = df.rename(columns={"hour": "time_slot"})
    required = ["route_short_name", "time_slot", "predicted_passengers"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Demand table is missing columns: {missing}")
    df["route_short_name"] = df["route_short_name"].fillna("").astype(str).str.strip()
    if (df["route_short_name"] == "").any():
        raise ValueError("Demand contains empty route names")
    unknown = sorted(set(df["route_short_name"]) - set(routes))
    if unknown:
        raise ValueError(f"Demand contains unknown routes: {unknown}")
    for col in ["time_slot", "predicted_passengers"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or not np.isfinite(df[col]).all():
            raise ValueError(f"Column '{col}' has missing, non-numeric, or non-finite values")
    if (df["predicted_passengers"] < 0).any():
        raise ValueError("predicted_passengers cannot be negative")
    if ((df["time_slot"] % 1 != 0) | (df["time_slot"] < 0) | (df["time_slot"] > 23)).any():
        raise ValueError("time_slot must be an integer from 0 to 23")
    df["time_slot"] = df["time_slot"].astype(int)
    if df.duplicated(["route_short_name", "time_slot"]).any():
        raise ValueError("Duplicate route/time_slot rows found")
    df["predicted_passengers"] = np.ceil(df["predicted_passengers"]).astype(int)
    return df.reset_index(drop=True)


def load_simulated_demand(routes: List[str], path: Path = config.SIMULATED_DEMAND_FILE) -> pd.DataFrame:
    """
    Aggregate SIMULATED passenger values by route/hour. This is demo data,
    not observed passenger counts and not Random Forest predictions.
    """
    df = _read_csv(path, dtype={"route_short_name": str})
    required = ["route_short_name", "hour", "passengers_SIMULATED"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    df["route_short_name"] = df["route_short_name"].fillna("").astype(str).str.strip()
    df = df[df["route_short_name"].isin(routes)].copy()
    out = (df.groupby(["route_short_name", "hour"], as_index=False)["passengers_SIMULATED"].sum()
             .rename(columns={"hour": "time_slot", "passengers_SIMULATED": "predicted_passengers"}))
    out["demand_source"] = "SIMULATED (stop_hour_sim.csv) - not ML output"
    return validate_demand(out, routes)
