"""
config.py - every adjustable setting of the OR-Tools bus allocation component lives here.

WHY: judges (and you) should be able to see every assumption in ONE place instead of
finding magic numbers buried in the code. Change a value here, re-run, and the results change.

Values marked ASSUMPTION are NOT taken from the TGSRTC data. They are planning knobs.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ----------------------------------------------------------------------------------
# Paths (relative to the repository root, so the code works on any computer)
# ----------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SELECTED_ROUTES_FILE = DATA_DIR / "selected_routes.csv"      # the 9 routes + their trip counts
TRIP_FILE = DATA_DIR / "trip_summary_clean.csv"              # one row per scheduled trip
SIMULATED_DEMAND_FILE = DATA_DIR / "stop_hour_sim.csv"       # SIMULATED passengers (not real!)

BUS_REQUIREMENTS_CSV = OUTPUT_DIR / "bus_requirements.csv"
BUS_REQUIREMENTS_SENSITIVITY_CSV = OUTPUT_DIR / "bus_requirements_sensitivity.csv"
ALLOCATION_RESULTS_CSV = OUTPUT_DIR / "allocation_results.csv"

MINUTES_PER_DAY = 1440


@dataclass
class AllocationParams:
    """All tunable parameters. Create one with defaults, or override any field."""

    # ASSUMPTION: passenger capacity of ONE bus (seated + standing). Not an official TGSRTC figure.
    bus_capacity: int = 50

    # ASSUMPTION: minutes a bus needs at the end of a trip before it can start the next one
    # (layover / turnaround). The TGSRTC schedule has NO turnaround column.
    turnaround_min: int = 10

    # Route-level upper bounds are the shared fleet size; the per-hour fleet
    # constraint is what prevents more than 20 buses being allocated in total.
    spare_bus_pct: float = 0.0

    # PROJECT ASSUMPTION: 20 buses are available across all 9 routes in each hour.
    fleet_size_override: Optional[int] = 20

    # PROJECT ASSUMPTION: count each bus once per hourly slot. Do not infer
    # multiple trips per bus from average trip duration.
    trips_per_bus_per_slot: Optional[float] = 1.0

    # Timetable minima are reported for reference, but are not hard constraints:
    # their combined value can exceed the 20-bus planning fleet.
    enforce_schedule_minimum: bool = False

    # load_ratio (= demand / allocated capacity) at or above this value is flagged NEAR_CAPACITY.
    near_capacity_threshold: float = 0.80

    # Integer scale used to represent service percentages in CP-SAT (1000 = 0.1% steps).
    # This is a numerical precision setting, not a passenger-capacity assumption.
    service_ratio_scale: int = 1000

    # CP-SAT solver settings
    solver_time_limit_s: float = 30.0
    solver_workers: int = 8


# Statuses written to the output CSV
STATUS_OK = "NORMAL"
STATUS_NEAR = "NEAR_CAPACITY"
STATUS_OVER = "OVERCROWDED"
