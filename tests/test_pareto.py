"""Tests for 3D Pareto frontier, crowding distance, and exact 3D hypervolume."""

from rtl_pareto.models import DesignKnobs, DesignNode, PPAMetrics, RunStatus
from rtl_pareto.pareto import (
    compute_crowding_distances,
    compute_hypervolume_3d,
    compute_pareto_ids,
    dominates,
)


def _make_node(nid: str, e: float, l: float, a: float, status: RunStatus = RunStatus.VERIFIED) -> DesignNode:
    return DesignNode(
        node_id=nid,
        campaign_id="c1",
        iteration=int(nid.split("_")[1]),
        status=status,
        knobs=DesignKnobs(),
        metrics=PPAMetrics(
            energy_pj=e,
            latency_ns=l,
            area=a,
            power_mw=1.0,
            critical_path_ns=l,
            fmax_mhz=1000.0 / l,
        ),
    )


def test_dominates_and_pareto_frontier():
    assert dominates((1.0, 2.0, 3.0), (1.0, 2.5, 3.0))
    assert not dominates((1.0, 2.0, 3.0), (1.0, 2.0, 3.0))
    assert not dominates((1.0, 3.0, 3.0), (2.0, 2.0, 3.0))

    nodes = [
        _make_node("run_0001", 10.0, 10.0, 100.0),  # Pareto (trade-off)
        _make_node("run_0002", 5.0, 15.0, 120.0),   # Pareto (lowest energy)
        _make_node("run_0003", 12.0, 6.0, 130.0),   # Pareto (lowest latency)
        _make_node("run_0004", 11.0, 11.0, 110.0),  # Dominated by run_0001
        _make_node("run_0005", 1.0, 1.0, 1.0, status=RunStatus.SIM_FAILED),  # Ignored
    ]
    pareto_ids = compute_pareto_ids(nodes)
    assert pareto_ids == {"run_0001", "run_0002", "run_0003"}


def test_crowding_distance_and_hypervolume_monotonicity():
    n1 = _make_node("run_0001", 20.0, 20.0, 200.0)
    n2 = _make_node("run_0002", 10.0, 25.0, 220.0)
    n3 = _make_node("run_0003", 25.0, 10.0, 210.0)
    n4 = _make_node("run_0004", 8.0, 8.0, 80.0)

    hv_initial = compute_hypervolume_3d([n1, n2, n3])
    hv_expanded = compute_hypervolume_3d([n1, n2, n3, n4])
    assert hv_initial > 0.0
    assert hv_expanded > hv_initial

    crowd = compute_crowding_distances([n1, n2, n3])
    assert len(crowd) == 3
    assert all(v > 0 for v in crowd.values())
