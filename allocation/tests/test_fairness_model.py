import pandas as pd
import pytest

from allocation.bus_allocation import solve_allocation
from allocation.config import AllocationParams


def make_inputs(demands, fleet=10, capacity=50):
    """Build small, transparent inputs for direct CP-SAT tests."""
    demand = pd.DataFrame(
        [
            {"route_short_name": route, "time_slot": hour, "predicted_passengers": passengers}
            for route, hour, passengers in demands
        ]
    )
    routes = sorted(demand["route_short_name"].unique())
    route_info = pd.DataFrame(
        {
            "estimated_minimum_buses": [1] * len(routes),
            "max_buses": [fleet] * len(routes),
            "capacity_per_bus_slot": [capacity] * len(routes),
            "trips_per_bus": [1.0] * len(routes),
        },
        index=routes,
    )
    hourly_sched = pd.DataFrame(
        [
            {"route_short_name": route, "hour": hour, "scheduled_buses_required": 0}
            for route, hour, _ in demands
        ]
    )
    params = AllocationParams(
        fleet_size_override=fleet,
        bus_capacity=capacity,
        enforce_schedule_minimum=False,
        solver_time_limit_s=20,
        solver_workers=1,
    )
    return demand, route_info, hourly_sched, params


def test_max_min_fairness_produces_proportional_service_in_simple_case():
    # 10 buses carry 500 passengers total. Equal 50% service is feasible:
    # A=5 buses (250/500), B=3 (150/300), C=2 (100/200).
    demand, route_info, schedule, params = make_inputs(
        [("A", 8, 500), ("B", 8, 300), ("C", 8, 200)],
        fleet=10,
    )

    raw, info = solve_allocation(demand, route_info, schedule, params)

    allocation = dict(zip(raw["route_short_name"], raw["allocated_buses"]))
    assert allocation == {"A": 5, "B": 3, "C": 2}
    assert info["minimum_route_hour_service_percentage"] == 50.0
    assert info["total_passengers_served"] == 500
    assert info["total_unmet_passengers"] == 500


def test_shared_fleet_limit_is_never_exceeded_in_any_hour():
    demand, route_info, schedule, params = make_inputs(
        [
            ("A", 8, 500), ("B", 8, 500), ("C", 8, 500),
            ("A", 9, 400), ("B", 9, 400), ("C", 9, 400),
        ],
        fleet=10,
    )

    raw, _ = solve_allocation(demand, route_info, schedule, params)

    totals = raw.groupby("time_slot")["allocated_buses"].sum()
    assert (totals <= 10).all()


def test_zero_demand_route_receives_no_bus_when_schedule_minimum_is_disabled():
    demand, route_info, schedule, params = make_inputs(
        [("A", 8, 100), ("B", 8, 0)],
        fleet=2,
    )

    raw, _ = solve_allocation(demand, route_info, schedule, params)

    allocation = dict(zip(raw["route_short_name"], raw["allocated_buses"]))
    assert allocation["B"] == 0
    assert allocation["A"] == 2


def test_timetable_minimum_is_respected_when_enabled():
    demand, route_info, schedule, params = make_inputs(
        [("A", 8, 100), ("B", 8, 100)],
        fleet=3,
    )
    schedule.loc[schedule["route_short_name"] == "A", "scheduled_buses_required"] = 1
    schedule.loc[schedule["route_short_name"] == "B", "scheduled_buses_required"] = 1
    params.enforce_schedule_minimum = True

    raw, _ = solve_allocation(demand, route_info, schedule, params)

    allocation = dict(zip(raw["route_short_name"], raw["allocated_buses"]))
    assert allocation["A"] >= 1
    assert allocation["B"] >= 1


def test_infeasible_timetable_minimum_is_reported():
    demand, route_info, schedule, params = make_inputs(
        [("A", 8, 100), ("B", 8, 100)],
        fleet=2,
    )
    schedule.loc[:, "scheduled_buses_required"] = 2
    params.enforce_schedule_minimum = True

    with pytest.raises(ValueError, match="cannot cover timetable minimum"):
        solve_allocation(demand, route_info, schedule, params)
