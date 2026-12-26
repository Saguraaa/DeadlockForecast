"""Causal frame storage and on-demand player windows."""

from pathlib import Path

import numpy as np
import polars as pl

from .hero_features import HERO_FEATURES, apply_public_life, build_hero_observations
from .lane_features import LANE_FEATURES, build_lane_features
from .map_features import attach_camps

GLOBAL_FEATURES = ("self_x", "self_y", "rift_lane", "rift_countdown")
WINDOW_FRAMES = 60
FRAME_SECONDS = 0.5
FORMAT_VERSION = 2


def build_frames(
    roster: pl.DataFrame,
    states: pl.DataFrame,
    minimap: pl.DataFrame,
    waves: pl.DataFrame,
    buildings: pl.DataFrame,
    *,
    economy: pl.DataFrame | None = None,
    kills: pl.DataFrame | None = None,
    mask_lane_proxies: bool = False,
) -> dict[str, np.ndarray]:
    """Construct observations on the sorted minimap clock."""
    times = minimap["match_s"].unique().sort().to_numpy().astype(np.float64)
    if not times.size:
        raise ValueError("Empty minimap clock")
    # 按队伍和英雄编号统一索引，保存每个观察者对各目标的独立视野。
    ordered = roster.sort("team_num", "hero_id")
    hero_ids = ordered["hero_id"].to_numpy().astype(np.int64)
    teams = ordered["team_num"].to_numpy().astype(np.int8)
    heroes, hero_mask, self_xy, self_mask, elapsed, respawn_mask = build_hero_observations(
        roster, states, minimap, times, hero_ids, economy=economy, kills=kills
    )
    lanes, lane_mask = build_lane_features(waves, buildings, times)
    # Lanes are numbered left-to-right in each observer's rotated view.
    lanes[:, 1] = lanes[:, 1, ::-1].copy()
    lane_mask[:, 1] = lane_mask[:, 1, ::-1].copy()
    if mask_lane_proxies:
        lanes[..., :2] = 0
        lane_mask[..., :2] = False
    global_values = np.zeros((times.size, hero_ids.size, 4), dtype=np.float32)
    global_mask = np.zeros(global_values.shape, dtype=bool)
    global_values[..., :2] = self_xy
    global_mask[..., :2] = self_mask
    return {
        "format_version": np.array(FORMAT_VERSION),
        "times": times,
        "hero_ids": hero_ids,
        "team_nums": teams,
        "observer_teams": np.array([2, 3], dtype=np.int8),
        "lane_ids": np.array([[1, 4, 6], [6, 4, 1]], dtype=np.int8),
        "hero_feature_names": np.array(HERO_FEATURES),
        "lane_feature_names": np.array(LANE_FEATURES),
        "global_feature_names": np.array(GLOBAL_FEATURES),
        "lane_proxies_enabled": np.array(not mask_lane_proxies),
        "heroes": heroes,
        "hero_mask": hero_mask,
        "seconds_since_respawn": elapsed,
        "respawn_mask": respawn_mask,
        "lanes": lanes,
        "lane_mask": lane_mask,
        "globals": global_values,
        "global_mask": global_mask,
    }


def _archived_sightings(frames: dict[str, np.ndarray], path: Path) -> np.ndarray:
    """Recover valid *current* minimap sightings even when the entire team was down."""
    times, ids = frames["times"], frames["hero_ids"]
    columns = [
        "match_s",
        "observer_team",
        "target_team",
        "target_hero_id",
        "visible_on_map",
        "map_x",
        "map_y",
    ]
    icons = pl.read_parquet(path, columns=columns).filter(
        pl.col("visible_on_map"),
        pl.col("map_x").is_between(0, 255),
        pl.col("map_y").is_between(0, 255),
    )
    slots = icons["target_hero_id"].replace_strict(dict(zip(ids.tolist(), range(len(ids)))))
    rows = np.searchsorted(times, icons["match_s"].to_numpy())
    targets = slots.to_numpy()
    teams = frames["team_nums"][targets]
    if (
        (rows >= len(times)).any()
        or not np.array_equal(times[rows], icons["match_s"].to_numpy())
        or not np.array_equal(teams, icons["target_team"].to_numpy())
        or not np.array_equal(5 - teams, icons["observer_team"].to_numpy())
    ):
        raise ValueError("Minimap clock or roster differs from v1 archive")
    sightings = np.zeros((len(times), len(ids)), dtype=bool)
    sightings[rows, targets] = True
    return sightings


def _upgrade_life(frames: dict[str, np.ndarray], path: Path, boon_dir: Path | None):
    """Adapt a v1 replay in memory, leaving the original archive and pair keys intact."""
    match = str(frames["match_id"].item())
    if not np.array_equal(frames["hero_feature_names"], HERO_FEATURES):
        raise ValueError("Incompatible v1 hero layout")
    if boon_dir is None:
        # Use the logical path before resolving Windows directory junctions.
        root = path.parent.parent
        if root.name == "features":
            boon_dir = root.parent / "boon" / match
        elif root.parent.name == "features" and root.name in ("original", "public"):
            boon_dir = root.parent.parent / "boon" / root.name / match
        else:
            raise ValueError("Pass boon_dir pointing to this match's Boon directory for v1")
    if boon_dir.name != match or path.parent.name != match:
        raise ValueError("Frame archive and Boon match IDs differ")
    kills = pl.read_parquet(boon_dir / "kills.parquet", columns=["match_s", "victim_hero_id"])
    elapsed, mask = apply_public_life(
        frames["times"],
        frames["hero_ids"],
        frames["team_nums"],
        frames["heroes"],
        frames["hero_mask"],
        frames["globals"][..., :2],
        frames["global_mask"][..., :2],
        kills,
        _archived_sightings(frames, boon_dir / "minimap.parquet"),
    )
    frames["seconds_since_respawn"] = elapsed
    frames["respawn_mask"] = mask
    frames["format_version"] = np.array(FORMAT_VERSION)


def load_archived_frames(path: Path) -> dict[str, np.ndarray]:
    """Read exactly the stored tensors for reproducing frozen baselines only."""
    with np.load(path, allow_pickle=False) as archive:
        version = archive["format_version"].item()
        if version not in (1, FORMAT_VERSION):
            raise ValueError(f"Unsupported frame archive version in {path}")
        return {name: archive[name] for name in archive.files}


def load_frames(path: Path, *, boon_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Load a match, resolving public life for older 6v6 archives using their kill log."""
    path = Path(path)
    frames = load_archived_frames(path)
    if frames["format_version"].item() == 1 and frames["hero_ids"].size == 12:
        _upgrade_life(frames, path, boon_dir)
    attach_camps(frames, path)
    return frames


def slice_window(
    frames: dict[str, np.ndarray],
    hero_id: int,
    frame_index: int,
    *,
    mask_lane_proxies: bool = False,
) -> dict[str, np.ndarray]:
    """Read 60 half-second slots through frame_index, with causal gap handling."""
    times = frames["times"]
    if not 0 <= frame_index < len(times):
        raise IndexError(f"Frame index outside match clock: {frame_index}")
    hero_ids = frames["hero_ids"]
    positions = np.flatnonzero(hero_ids == hero_id)
    if positions.size != 1:
        raise ValueError(f"Unknown hero ID {hero_id}")
    observer = positions.item()
    teams = frames["team_nums"]
    slots = np.arange(teams.size)
    # 切片先放本人，再排队友和敌人。兵线、建筑和营地也要与该玩家所属队伍的方向一致。
    order = np.r_[
        observer,
        slots[(teams == teams[observer]) & (slots != observer)],
        slots[teams != teams[observer]],
    ]
    team_index = np.flatnonzero(frames["observer_teams"] == teams[observer]).item()
    # 第一个时刻为决策前 29.5 秒。每个时刻只向前查找最近观测，间隔达到半秒就标为缺帧。
    target_times = times[frame_index] - FRAME_SECONDS * np.arange(WINDOW_FRAMES - 1, -1, -1)
    history = np.searchsorted(times[: frame_index + 1], target_times, side="right") - 1
    observed = (history >= 0) & (target_times - times[history.clip(min=0)] < FRAME_SECONDS)
    history = history.clip(min=0)
    result = {
        "times": target_times,
        "source_frame_indices": np.where(observed, history, -1),
        "hero_ids": hero_ids[order],
        "lane_ids": frames["lane_ids"][team_index],
    }
    if "camp_xy" in frames:
        known = frames["camp_mask"][history] & observed[:, None]
        result["camp_xy"] = frames["camp_xy"]
        result["camp_available"] = frames["camp_available"][history] & known
        result["camp_mask"] = known
    if "seconds_since_respawn" in frames:
        elapsed = frames["seconds_since_respawn"][history[:, None], order]
        known = frames["respawn_mask"][history[:, None], order] & observed[:, None]
        result["seconds_since_respawn"] = np.where(known, elapsed, 0)
        result["respawn_mask"] = known
    for values_key, mask_key in (
        ("heroes", "hero_mask"),
        ("lanes", "lane_mask"),
        ("globals", "global_mask"),
    ):
        values, valid = frames[values_key], frames[mask_key]
        if values_key == "heroes":
            # 固定观察者这一维，再从其视角读取所有目标，避免误用敌人自己的全量状态。
            values = values[history[:, None], observer, order]
            valid = valid[history[:, None], observer, order]
        elif values_key == "lanes":
            values = values[history, team_index]
            valid = valid[history, team_index]
            if mask_lane_proxies:
                valid[..., :2] = False
        else:
            values = values[history, observer]
            valid = valid[history, observer]
        valid &= observed.reshape((-1,) + (1,) * (valid.ndim - 1))
        result[values_key] = np.where(valid, values, 0)
        result[mask_key] = valid
    return result
