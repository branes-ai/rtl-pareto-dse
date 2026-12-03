"""3D Pareto frontier computation, crowding distance, and exact hypervolume."""

from __future__ import annotations

from rtl_pareto.models import DesignNode, RunStatus


def dominates(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """Return True if objective vector `a` Pareto-dominates `b` (minimization)."""
    return (
        a[0] <= b[0]
        and a[1] <= b[1]
        and a[2] <= b[2]
        and (a[0] < b[0] or a[1] < b[1] or a[2] < b[2])
    )


def _vector(node: DesignNode) -> tuple[float, float, float]:
    assert node.metrics is not None
    return (node.metrics.energy_pj, node.metrics.latency_ns, node.metrics.area)


def compute_pareto_ids(nodes: list[DesignNode]) -> set[str]:
    """Return node_ids of all non-dominated VERIFIED designs in (energy, latency, area)."""
    valid = [n for n in nodes if n.status == RunStatus.VERIFIED and n.metrics is not None]
    if not valid:
        return set()

    vectors = {n.node_id: _vector(n) for n in valid}
    pareto_ids: set[str] = set()
    for cand in valid:
        vc = vectors[cand.node_id]
        is_dom = False
        for other in valid:
            if other.node_id == cand.node_id:
                continue
            if dominates(vectors[other.node_id], vc):
                is_dom = True
                break
        if not is_dom:
            pareto_ids.add(cand.node_id)
    return pareto_ids


def update_pareto_flags(nodes: list[DesignNode]) -> set[str]:
    """Mutate `is_pareto` across all nodes and return the Pareto node_id set."""
    pareto_ids = compute_pareto_ids(nodes)
    for node in nodes:
        node.is_pareto = node.node_id in pareto_ids
    return pareto_ids


def compute_crowding_distances(pareto_nodes: list[DesignNode]) -> dict[str, float]:
    """Compute normalized 3D crowding distance for Pareto-optimal nodes."""
    valid = [n for n in pareto_nodes if n.metrics is not None]
    if not valid:
        return {}
    if len(valid) <= 2:
        return {n.node_id: float("inf") for n in valid}

    distances: dict[str, float] = {n.node_id: 0.0 for n in valid}
    vecs = {n.node_id: _vector(n) for n in valid}

    for dim in range(3):
        ordered = sorted(valid, key=lambda n: vecs[n.node_id][dim])
        min_v = vecs[ordered[0].node_id][dim]
        max_v = vecs[ordered[-1].node_id][dim]
        span = max_v - min_v
        distances[ordered[0].node_id] = float("inf")
        distances[ordered[-1].node_id] = float("inf")
        if span <= 1e-12:
            continue
        for i in range(1, len(ordered) - 1):
            prev_v = vecs[ordered[i - 1].node_id][dim]
            next_v = vecs[ordered[i + 1].node_id][dim]
            if distances[ordered[i].node_id] != float("inf"):
                distances[ordered[i].node_id] += (next_v - prev_v) / span
    return distances


def _hypervolume_2d(points_2d: list[tuple[float, float]], ref_x: float, ref_y: float) -> float:
    """Exact 2D dominated area below (ref_x, ref_y) for minimization."""
    pts = [(x, y) for x, y in points_2d if x < ref_x and y < ref_y]
    if not pts:
        return 0.0
    pts.sort(key=lambda p: (p[0], p[1]))
    area = 0.0
    best_y = ref_y
    prev_x = pts[0][0]
    for x, y in pts:
        if x > prev_x and best_y < ref_y:
            area += (x - prev_x) * (ref_y - best_y)
        prev_x = x
        if y < best_y:
            best_y = y
    if prev_x < ref_x and best_y < ref_y:
        area += (ref_x - prev_x) * (ref_y - best_y)
    return area


def compute_hypervolume_3d(nodes: list[DesignNode]) -> float:
    """Compute exact normalized 3D hypervolume in [0, 1] over VERIFIED designs.

    Uses min-max normalization over valid designs with a 1.1x reference point so
    the hypervolume monotonically reflects frontier expansion within a campaign.
    """
    valid = [n for n in nodes if n.status == RunStatus.VERIFIED and n.metrics is not None]
    if not valid:
        return 0.0

    raw = [_vector(n) for n in valid]
    max_e = max(v[0] for v in raw) * 1.1 or 1.0
    max_l = max(v[1] for v in raw) * 1.1 or 1.0
    max_a = max(v[2] for v in raw) * 1.1 or 1.0

    norm_pts = sorted(((e / max_e, l / max_l, a / max_a) for e, l, a in raw), key=lambda p: p[2])
    ref_x, ref_y, ref_z = 1.0, 1.0, 1.0

    hv = 0.0
    active_2d: list[tuple[float, float]] = []
    idx = 0
    n_pts = len(norm_pts)
    while idx < n_pts:
        z_cur = norm_pts[idx][2]
        while idx < n_pts and norm_pts[idx][2] == z_cur:
            active_2d.append((norm_pts[idx][0], norm_pts[idx][1]))
            idx += 1
        z_next = norm_pts[idx][2] if idx < n_pts else ref_z
        dz = z_next - z_cur
        if dz > 0:
            hv += _hypervolume_2d(active_2d, ref_x, ref_y) * dz
    return round(hv, 6)
