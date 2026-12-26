"""Causal lane snapshots from Boon replay tables."""

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import polars as pl

LANE_FEATURES = (
    "own_wave_progress",
    "enemy_wave_progress",
    "own_guardian_alive",
    "enemy_guardian_alive",
    "own_walker_alive",
    "enemy_walker_alive",
)

_TEAMS = (2, 3)
_LANES = (1, 4, 6)
_MAX_WAVE_AGE_S = 1.1
_PACK_SPAN = 900.0

# Ordered landmarks from team 2 base to team 3 base. Intermediate landmarks
# are the Walker and Guardian positions from the reference replay's map.
_ROUTES = {
    1: ((0, -10624), (-6272, -4736), (-8192, -1856), (-7040, 1984), (-5416, 5024), (0, 10846)),
    4: ((0, -10624), (-1288, -3472), (0, -1792), (0, 1792), (1288, 3472), (0, 10846)),
    6: ((0, -10624), (5628, -5060), (7040, -1984), (8128, 1856), (6443.9375, 4776.375), (0, 10846)),
}


def _project_onto_route(points: np.ndarray, route: Sequence[tuple[float, float]]) -> np.ndarray:
    # 把小兵投影到最近的路线线段，以沿路距离占整条路线的比例表示推进程度。
    vertices = np.asarray(route, dtype=np.float64)
    segments = np.diff(vertices, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    offsets = points[:, None, :] - vertices[:-1]
    fractions = np.clip((offsets * segments).sum(axis=2) / lengths**2, 0, 1)
    residuals = offsets - fractions[:, :, None] * segments
    nearest = (residuals**2).sum(axis=2).argmin(axis=1)
    distance_at_start = np.r_[0.0, np.cumsum(lengths[:-1])]
    distance = (
        distance_at_start[nearest] + fractions[np.arange(len(points)), nearest] * lengths[nearest]
    )
    return distance / lengths.sum()


def _wave_progress(
    rows: pl.DataFrame, lane: int, team: int, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coords = rows.select("x", "y").to_numpy()
    progress = _project_onto_route(coords, _ROUTES[lane])
    if team == 3:
        progress = 1.0 - progress

    route_length = np.linalg.norm(np.diff(_ROUTES[lane], axis=0), axis=1).sum()
    pack_span = _PACK_SPAN / route_length
    wave_times = rows["match_s"].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(np.diff(wave_times)) + 1, len(wave_times)]
    sample_times = []
    samples = []
    for start, stop in pairwise(boundaries):
        positions = np.sort(progress[start:stop])
        # 至少两名小兵相互接近才算一波兵。用最靠前一组的中位位置，减小单个离群点的影响。
        pairs = np.flatnonzero(np.diff(positions) <= pack_span)
        if not pairs.size:
            continue
        front = pairs[-1] + 1
        rear = np.searchsorted(positions, positions[front] - pack_span)
        sample_times.append(wave_times[start])
        samples.append(np.median(positions[rear : front + 1]))

    values = np.zeros(len(times), dtype=np.float32)
    valid = np.zeros(len(times), dtype=bool)
    if samples:
        sample_times = np.asarray(sample_times)
        # 半秒帧只能沿用此前的兵线观测，超过时效就清除对应有效标记。
        index = np.searchsorted(sample_times, times, side="right") - 1
        candidate = index.clip(min=0)
        valid = (index >= 0) & (times - sample_times[candidate] <= _MAX_WAVE_AGE_S)
        values[valid] = np.asarray(samples)[candidate[valid]]
    return values, valid


def build_lane_features(
    waves: pl.DataFrame, buildings: pl.DataFrame, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return values and validity with axes (time, observer team, lane, feature)."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("times must contain finite match seconds in ascending order")
    values = np.zeros((len(times), 2, 3, len(LANE_FEATURES)), dtype=np.float32)
    valid = np.zeros(values.shape, dtype=bool)
    wave_groups = (
        waves.filter(pl.all_horizontal(pl.col("match_s", "x", "y").is_finite()))
        .sort("match_s")
        .partition_by(["team_num", "lane"], as_dict=True)
        if waves.height
        else {}
    )
    building_groups = (
        buildings.partition_by(["team_num", "lane", "kind"], as_dict=True)
        if buildings.height
        else {}
    )

    for team_index, team in enumerate(_TEAMS):
        for lane_index, lane in enumerate(_LANES):
            wave = wave_groups.get((team, lane))
            if wave is not None:
                progress, observed = _wave_progress(wave, lane, team, times)
                values[:, team_index, lane_index, 0] = progress
                values[:, 1 - team_index, lane_index, 1] = progress
                valid[:, team_index, lane_index, 0] = observed
                valid[:, 1 - team_index, lane_index, 1] = observed

            for kind, feature in (("guardian", 2), ("walker", 4)):
                building = building_groups.get((team, lane, kind))
                if building is None or building.height != 1:
                    continue
                destroyed = building["destroyed_s"].item()
                if destroyed is None:
                    alive = np.ones(len(times), dtype=bool)
                    known = alive
                elif not np.isfinite(destroyed):
                    continue
                elif kind == "guardian":
                    # 守卫只有整秒级摧毁时间，等这一秒结束再置为已摧毁，避免提前暴露结果。
                    alive = times < destroyed + 1
                    known = np.ones(len(times), dtype=bool)
                else:
                    alive = times < destroyed
                    known = np.ones(len(times), dtype=bool)

                values[:, team_index, lane_index, feature] = alive
                values[:, 1 - team_index, lane_index, feature + 1] = alive
                valid[:, team_index, lane_index, feature] = known
                valid[:, 1 - team_index, lane_index, feature + 1] = known
    return values, valid
