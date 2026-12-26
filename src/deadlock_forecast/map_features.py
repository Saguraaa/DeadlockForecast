"""Shared spatial observations for the ST encoder. Coordinates are in world units."""

from pathlib import Path

import numpy as np

from .lane_features import _ROUTES

MAP_VERSION = "map-v1"
MAX_CAMPS = 64
CAMP_FIELDS = ("camp_xy", "camp_available", "camp_mask")


def attach_camps(frames: dict, path: Path) -> None:
    """Attach a versioned map supplement without rewriting archived observations."""
    if any(key in frames for key in CAMP_FIELDS):
        if not all(key in frames for key in CAMP_FIELDS):
            raise ValueError("Incomplete embedded camp data")
        return
    cohort = path.parent.parent
    if cohort.name not in ("original", "public") or cohort.parent.name != "features":
        return
    root = cohort.parent.parent
    folder = root / MAP_VERSION
    if (root / "map-v1-500" / cohort.name / (path.parent.name + ".npz")).is_file():
        folder = root / "map-v1-500"
    file = folder / cohort.name / (path.parent.name + ".npz")
    with np.load(file, allow_pickle=False) as supplement:
        if (
            supplement["version"].item() != MAP_VERSION
            or supplement["match_id"].item() != frames["match_id"].item()
            or not np.array_equal(supplement["times"], frames["times"])
        ):
            raise ValueError(f"Map clock, version or match mismatch in {file}")
        frames.update({field: supplement[field] for field in CAMP_FIELDS})
    if frames["camp_available"].shape != (len(frames["times"]), len(frames["camp_xy"])) or (
        frames["camp_mask"].shape != frames["camp_available"].shape
    ):
        raise ValueError(f"Incorrect camp dimensions in {file}")


def map_points(lanes, lane_mask, lane_ids, camp_xy=None, camp_available=None, camp_mask=None):
    """Return (layer, positions, known, present) for the two fronts and live camps.

    Each wave's progress is measured from its own base. Interpolate on cumulative
    route length, then rotate team 3 just as the landmark renderer does.
    """
    ids = tuple(lane_ids)
    if ids not in ((1, 4, 6), (6, 4, 1)):
        raise ValueError("Unknown observer lane order")
    rotated = ids == (6, 4, 1)
    length = len(lanes)
    routes = np.asarray([_ROUTES[lane] for lane in ids], dtype=np.float64)
    if rotated:
        routes = -routes[:, ::-1]
    result = []
    for side in (0, 1):
        progress = lanes[..., side].astype(np.float64)
        known = lane_mask[..., side] & np.isfinite(progress) & (progress >= 0) & (progress <= 1)
        # 两边的进度都从各自基地量起。把敌方进度反向，才能在同一条路线坐标轴上插值。
        fraction = np.where(known, 1 - progress if side else progress, 0.0)
        xy = np.empty((length, 3, 2), dtype=np.float64)
        for j, route in enumerate(routes):
            knots = np.r_[0.0, np.linalg.norm(np.diff(route, axis=0), axis=1).cumsum()]
            knots /= knots[-1]
            for k in (0, 1):
                xy[:, j, k] = np.interp(fraction[:, j], knots, route[:, k])
        result.append((side, xy, known, known))

    centers = np.zeros((MAX_CAMPS, 2), dtype=np.float32)
    known = np.zeros((length, MAX_CAMPS), dtype=bool)
    present = np.zeros_like(known)
    if any(v is not None for v in (camp_xy, camp_available, camp_mask)):
        if any(v is None for v in (camp_xy, camp_available, camp_mask)):
            raise ValueError("Incomplete camp observations")
        count = len(camp_xy)
        if (
            count > MAX_CAMPS
            or camp_xy.shape != (count, 2)
            or camp_available.shape != (length, count)
            or camp_mask.shape != camp_available.shape
            or not np.isfinite(camp_xy).all()
        ):
            raise ValueError("Invalid camp coordinates or shape")
        # 野怪营地与兵线采用同一观察方向。保留已知状态与实际存活两种标记，区分未知和已清空。
        centers[:count] = -camp_xy if rotated else camp_xy
        known[:, :count] = camp_mask
        present[:, :count] = camp_mask & camp_available
    result.append((6, np.broadcast_to(centers, (length, MAX_CAMPS, 2)), known, present))
    return result
