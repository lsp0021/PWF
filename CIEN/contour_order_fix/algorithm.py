"""Restore polygon order and resample each contour to 128 points."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError

TARGET_POLYGON_POINTS = 128


def polygon_to_points(polygon):
    if len(polygon) % 2 != 0:
        raise ValueError(f"Segmentation polygon has odd coordinate count: {len(polygon)}")
    return [(float(polygon[index]), float(polygon[index + 1])) for index in range(0, len(polygon), 2)]


def points_to_polygon(points):
    polygon = []
    for x, y in points:
        polygon.extend([x, y])
    return polygon


def signed_polygon_area(points):
    signed_area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        signed_area += point[0] * next_point[1] - next_point[0] * point[1]
    return signed_area / 2.0


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    return abs(signed_polygon_area(points))


def insert_points_preserving_order(points, target_count=None):
    """Densify an existing closed polygon without changing any original vertex.

    Keep the original first point, direction, duplicates and cyclic adjacency.
    Give each original edge one segment. Assign each additional segment to the
    edge with the longest current subsegment, then insert evenly spaced points
    on that original edge. Ties follow the original edge index. Never downsample.
    """
    original = list(points)
    coordinates = np.asarray(original, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(original) < 3
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Expected at least three finite polygon points")
    if target_count is None:
        return original
    if target_count < 1 or int(target_count) != target_count:
        raise ValueError("target_count must be a positive integer")
    target_count = int(target_count)
    if len(original) >= target_count:
        return original
    lengths = np.linalg.norm(np.roll(coordinates, -1, axis=0) - coordinates, axis=1)
    if not np.any(lengths > 0):
        raise ValueError("Cannot insert points into a zero-length polygon")
    segments = np.ones(len(original), dtype=int)
    for _ in range(target_count - len(original)):
        edge = int(np.argmax(lengths / segments))
        segments[edge] += 1
    inserted = []
    for index, start in enumerate(original):
        inserted.append(start)
        end = original[(index + 1) % len(original)]
        for part in range(1, int(segments[index])):
            ratio = part / int(segments[index])
            inserted.append((start[0] + (end[0] - start[0]) * ratio, start[1] + (end[1] - start[1]) * ratio))
    return inserted


def resample_polygon_points(points, target_count):
    """Return exactly target_count points while preserving traversal and start.

    Short polygons keep the existing original-edge insertion algorithm. Long
    polygons are sampled at equal arc-length intervals around the closed path;
    this necessarily replaces some original vertices. Equal-size inputs are
    unchanged. Zero-length edges are ignored only during downsampling.
    """
    if target_count is None:
        target_count = TARGET_POLYGON_POINTS
    if target_count < 3 or int(target_count) != target_count:
        raise ValueError("target_count must be an integer of at least three")
    target_count = int(target_count)
    original = insert_points_preserving_order(points, target_count)
    if len(original) == target_count:
        return original

    coordinates = np.asarray(original, dtype=float)
    following = np.roll(coordinates, -1, axis=0)
    lengths = np.linalg.norm(following - coordinates, axis=1)
    positive = lengths > 0
    if not np.any(positive):
        raise ValueError("Cannot resample a zero-length polygon")
    starts, ends, lengths = coordinates[positive], following[positive], lengths[positive]
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    positions = np.linspace(0.0, cumulative[-1], target_count, endpoint=False)
    edges = np.searchsorted(cumulative[1:], positions, side="right")
    ratios = (positions - cumulative[edges]) / lengths[edges]
    sampled = starts[edges] + ratios[:, None] * (ends[edges] - starts[edges])
    result = [tuple(point) for point in sampled]
    result[0] = original[0]
    return result


def order_polygon(polygon, target_count=TARGET_POLYGON_POINTS):
    """Restore a predicted polygon's traversal and return its coordinates and area."""
    points = restore_contour_order(polygon_to_points(polygon))
    ordered = normalize_orientation_and_start(resample_polygon_points(points, target_count))
    if len(ordered) != target_count:
        raise ValueError(f"Expected {target_count} contour points, got {len(ordered)}")
    return points_to_polygon(ordered), polygon_area(ordered)


def remove_duplicates(points, tolerance=1e-4):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite points with shape [N, 2]")
    retained = []
    for index, point in enumerate(points):
        if not retained or np.all(np.linalg.norm(points[retained] - point, axis=1) > tolerance):
            retained.append(index)
    return points[retained].copy(), retained


def compute_distance_matrix(points):
    return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)


def choose_tail_or_leftmost(points, tail_endpoint=None):
    # SemiAnnotation has no verified tail endpoint; leftmost is only a proxy.
    if tail_endpoint is not None:
        return int(np.argmin(np.linalg.norm(points - tail_endpoint, axis=1)))
    return int(np.lexsort((points[:, 1], points[:, 0]))[0])


def nearest_neighbor_tour(points, distances, start_idx, k_neighbors=6, direction_weight=0.5):
    visited = np.zeros(len(points), dtype=bool)
    tour = [start_idx]
    visited[start_idx] = True
    while len(tour) < len(points):
        current = tour[-1]
        remaining = np.flatnonzero(~visited)
        candidates = remaining[np.argsort(distances[current, remaining], kind="stable")[:k_neighbors]]
        costs = distances[current, candidates].copy()
        if len(tour) > 1 and direction_weight:
            v = points[current] - points[tour[-2]]
            u = points[candidates] - points[current]
            cosine = (u @ v) / (np.linalg.norm(v) * distances[current, candidates])
            costs *= 1 + direction_weight * (1 - np.clip(cosine, -1, 1))
        following = int(candidates[np.argmin(costs)])
        tour.append(following)
        visited[following] = True
    return np.asarray(tour, dtype=int)


def edge_pairs(n):
    i, j = np.triu_indices(n, k=2)
    keep = ~((i == 0) & (j == n - 1))
    return i[keep], j[keep]


def crossing_pairs(points):
    """Nonadjacent segment intersection, including collinear touching/overlap."""
    i, j = edge_pairs(len(points))
    if not len(i):
        return i, j
    a, b = points[i], points[(i + 1) % len(points)]
    c, d = points[j], points[(j + 1) % len(points)]

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    o1, o2 = cross(b - a, c - a), cross(b - a, d - a)
    o3, o4 = cross(d - c, a - c), cross(d - c, b - c)
    eps = 1e-9

    def on_segment(start, p, end):
        return np.all((p >= np.minimum(start, end) - eps) & (p <= np.maximum(start, end) + eps), axis=1)

    hit = (((o1 > eps) & (o2 < -eps)) | ((o1 < -eps) & (o2 > eps))) & (
        ((o3 > eps) & (o4 < -eps)) | ((o3 < -eps) & (o4 > eps))
    )
    hit |= (np.abs(o1) <= eps) & on_segment(a, c, b)
    hit |= (np.abs(o2) <= eps) & on_segment(a, d, b)
    hit |= (np.abs(o3) <= eps) & on_segment(c, a, d)
    hit |= (np.abs(o4) <= eps) & on_segment(c, b, d)
    return i[hit], j[hit]


def full_two_opt(tour, points, distances, max_iter=100):
    """Best Euclidean improvement per iteration, including the closing edge.

    Crossing reversals also remain eligible; equal-length degenerate reversals
    must reduce intersections to prevent oscillation.
    """
    tour = np.array(tour, dtype=int, copy=True)
    i, j = edge_pairs(len(tour))
    for _ in range(max_iter):
        if not len(i):
            break
        a, b, c, d = tour[i], tour[(i + 1) % len(tour)], tour[j], tour[(j + 1) % len(tour)]
        delta = distances[a, c] + distances[b, d] - distances[a, b] - distances[c, d]
        best = int(np.argmin(delta))
        if delta[best] < -1e-9:
            lo, hi = int(i[best]) + 1, int(j[best]) + 1
            tour[lo:hi] = tour[lo:hi][::-1]
            continue
        ci, cj = crossing_pairs(points[tour])
        repaired = False
        for left, right in zip(ci, cj):
            proposal = tour.copy()
            proposal[left + 1 : right + 1] = proposal[left + 1 : right + 1][::-1]
            old_length = distances[tour, np.roll(tour, -1)].sum()
            new_length = distances[proposal, np.roll(proposal, -1)].sum()
            if new_length <= old_length + 1e-9 and len(crossing_pairs(points[proposal])[0]) < len(ci):
                tour = proposal
                repaired = True
                break
        if not repaired:
            break
    return tour


def normalize_orientation_and_start(points, tail_endpoint=None):
    points = np.array(points, copy=True)
    following = np.roll(points, -1, axis=0)
    if np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]) > 0:
        points = points[::-1]
    return np.roll(points, -choose_tail_or_leftmost(points, tail_endpoint), axis=0)


def normalize_tour(tour, points):
    """Use a consistent orientation and starting point for comparing tours."""
    tour = np.array(tour, dtype=int)
    p = points[tour]
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) > 0:
        tour = tour[::-1]
    start = choose_tail_or_leftmost(points)
    return np.roll(tour, -int(np.flatnonzero(tour == start)[0]))


def hull_insertion(points, distances):
    """Start with the convex hull, then take the cheapest point/edge insertion."""
    try:
        tour = ConvexHull(points).vertices.tolist()
    except QhullError:
        tour = [int(np.argmin(points[:, 0])), int(np.argmax(points[:, 0]))]
        tour = list(dict.fromkeys(tour))
    remaining = sorted(set(range(len(points))) - set(tour))
    while remaining:
        t, r = np.asarray(tour), np.asarray(remaining)
        cost = (
            distances[t[:, None], r]
            + distances[r, np.roll(t, -1)[:, None]]
            - distances[t, np.roll(t, -1)][:, None]
        )
        edge, pos = np.unravel_index(int(np.argmin(cost)), cost.shape)
        tour.insert(int(edge) + 1, remaining.pop(int(pos)))
    return np.asarray(tour)


def farthest_insertion(points, distances):
    """Choose the farthest unvisited point, then its cheapest insertion edge."""
    a, b = np.unravel_index(int(np.argmax(distances)), distances.shape)
    tour = [int(a), int(b)]
    remaining = sorted(set(range(len(points))) - set(tour))
    while remaining:
        r, t = np.asarray(remaining), np.asarray(tour)
        pos = int(np.argmax(distances[r[:, None], t].min(axis=1)))
        v = remaining.pop(pos)
        delta = distances[t, v] + distances[v, np.roll(t, -1)] - distances[t, np.roll(t, -1)]
        tour.insert(int(np.argmin(delta)) + 1, v)
    return np.asarray(tour)


def relocate_one(tour, distances, limit=128):
    """Best-improvement Or-opt with one point, including the closing edge."""
    tour = np.array(tour, copy=True)
    for _ in range(limit):
        v, prev, nxt = tour, np.roll(tour, 1), np.roll(tour, -1)
        delta = (distances[prev, nxt] - distances[prev, v] - distances[v, nxt])[:, None]
        delta = (
            delta
            + distances[tour[None, :], v[:, None]]
            + distances[v[:, None], nxt[None, :]]
            - distances[tour, nxt][None, :]
        )
        ids = np.arange(len(tour))
        delta[ids, ids] = np.inf
        delta[ids, (ids - 1) % len(tour)] = np.inf
        i, j = np.unravel_index(int(np.argmin(delta)), delta.shape)
        if delta[i, j] >= -1e-9:
            break
        value, after = int(tour[i]), int(tour[j])
        sequence = tour.tolist()
        sequence.remove(value)
        sequence.insert(sequence.index(after) + 1, value)
        tour = np.asarray(sequence)
    return tour


def restore_contour_order(
    points, tail_endpoint=None, direction_weight=0.5, k_neighbors=6, max_iter=512, duplicate_tolerance=1e-4
):
    """Order the contour with multiple starting tours, 2-opt and single-point reinsertion.

    Try up to 20 initial tours and four rounds of reinsertion. Preserve the
    coordinates of distinct points. The tail endpoint only determines where
    the final contour starts.
    """
    unique, _ = remove_duplicates(points, duplicate_tolerance)
    if len(unique) < 3:
        raise ValueError("Fewer than three distinct points")
    if k_neighbors < 1 or max_iter < 1:
        raise ValueError("k_neighbors and max_iter must be positive")
    distances = compute_distance_matrix(unique)
    start = choose_tail_or_leftmost(unique)
    seeds = []
    # Start with two nearest-neighbor tours, hull insertion and farthest insertion.
    for weight in (direction_weight, 0.0):
        tour = nearest_neighbor_tour(unique, distances, start, k_neighbors, weight)
        seeds.append(normalize_tour(full_two_opt(tour, unique, distances, 100), unique))
    seeds.append(normalize_tour(hull_insertion(unique, distances), unique))
    seeds.append(normalize_tour(farthest_insertion(unique, distances), unique))
    angles = np.argsort(np.arctan2(unique[:, 1] - unique[:, 1].mean(), unique[:, 0] - unique[:, 0].mean()))
    anchors = np.unique(angles[np.linspace(0, len(unique) - 1, min(8, len(unique))).astype(int)])
    for anchor in anchors:
        for weight in (0.0, direction_weight):
            seeds.append(nearest_neighbor_tour(unique, distances, int(anchor), k_neighbors, weight))
    unique_seeds = {tuple(normalize_tour(tour, unique)): tour for tour in seeds}
    choices = [full_two_opt(tour, unique, distances, max_iter) for tour in unique_seeds.values()]
    best = min(choices, key=lambda tour: float(distances[tour, np.roll(tour, -1)].sum()))
    for _ in range(4):
        before = float(distances[best, np.roll(best, -1)].sum())
        best = full_two_opt(relocate_one(best, distances, limit=128), unique, distances, max_iter)
        if float(distances[best, np.roll(best, -1)].sum()) >= before - 1e-9:
            break
    return normalize_orientation_and_start(unique[best], tail_endpoint)
