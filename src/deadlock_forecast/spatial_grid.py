"""Player-perspective map layers for waves, buildings and camps."""

import numpy as np

from .lane_features import _ROUTES, LANE_FEATURES
from .map_features import map_points

GRID_CHANNELS = (
    "own_wave",
    "enemy_wave",
    "own_guardian_alive",
    "enemy_guardian_alive",
    "own_walker_alive",
    "enemy_walker_alive",
    "camp_available",
    "camp_clear_decay",
)
WORLD_HALF_EXTENT = 12_000


def render_grid(window: dict, size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize one slice_window result into binary occupancy and observation masks.

    Output shapes are [T, 8, size, size] (float32) and [T, 8] (bool).
    Columns increase with X, rows with -Y. For grid_sample with align_corners=False
    use (x, -y) / WORLD_HALF_EXTENT. Overlapping points occupy one cell.

    True means at least one entity has a known state on this layer, including a
    known absence (e.g. a destroyed tower). An empty cell does not imply that all
    entities were observed. Keep the original per-entity masks and last-seen ages.
    Layer 7 (time since clearing) is reserved and always masked.
    """
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 1:
        raise ValueError("Expected a positive integer grid size")
    lanes, lane_mask = window["lanes"], window["lane_mask"]
    lane_ids = tuple(window["lane_ids"])
    if lane_ids not in ((1, 4, 6), (6, 4, 1)):
        raise ValueError("Unknown observer lane order")
    frames = len(lanes)
    values = np.zeros((frames, len(GRID_CHANNELS), size, size), dtype=np.float32)
    valid = np.zeros(values.shape[:2], dtype=bool)

    def paint(layer, xy, known, present):
        # Omit invalid positions rather than pinning them to the edge or origin.
        inside = (np.abs(xy) <= WORLD_HALF_EXTENT).all(axis=-1)
        # 已知建筑被摧毁时，该层可有效但没有对应亮点。掩码区分这种情况和整层未知。
        valid[:, layer] = (known & (~present | inside)).any(axis=1)
        time, slot = np.nonzero(known & present & inside)
        points = xy[time, slot] * (1, -1)
        cells = (points + WORLD_HALF_EXTENT) * size / (2 * WORLD_HALF_EXTENT)
        col, row = cells.astype(np.intp).clip(0, size - 1).T
        values[time, layer, row, col] = 1

    # 兵线和营地先投影到观察者视角。索引 7 预留给清营时间，本版始终屏蔽。
    for layer, xy, known, present in map_points(
        lanes,
        lane_mask,
        lane_ids,
        window.get("camp_xy"),
        window.get("camp_available"),
        window.get("camp_mask"),
    ):
        paint(layer, xy, known, present)

    # The positions in _ROUTES are defined in team-2 world coordinates.
    routes = np.array([_ROUTES[lane] for lane in lane_ids])
    if lane_ids == (6, 4, 1):
        # 第 3 队视角旋转 180 度，同时反转路径上的地标顺序，使路径仍从己方基地指向敌方。
        routes = -routes[:, ::-1]
    for layer, landmark in enumerate((2, 3, 1, 4), start=2):
        field = LANE_FEATURES.index(GRID_CHANNELS[layer])
        xy = np.broadcast_to(routes[:, landmark], (frames, 3, 2))
        paint(layer, xy, lane_mask[..., field], lanes[..., field] == 1)

    return values, valid
