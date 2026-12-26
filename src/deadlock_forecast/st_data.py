"""Player observations and separate supervision for the ST encoder."""

from pathlib import Path

import numpy as np
import polars as pl
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .hero_features import HERO_FEATURES
from .protocol import SCORE_KEYS
from .replay_windows import FRAME_SECONDS, WINDOW_FRAMES, load_frames, slice_window
from .spatial_grid import WORLD_HALF_EXTENT, render_grid

HORIZONS = (0, 5, 10, 15, 30)
GRID_SIZE = 64
_ANCHORS = 10
_TIME_ATOL = 1e-6
_STRIDE_SECONDS = 5
_HEROES_PER_TEAM = 6
_ALIVE = HERO_FEATURES.index("is_alive")
_VISIBLE = HERO_FEATURES.index("is_visible")


def _match_cohorts(rows: pl.DataFrame) -> dict[int, str]:
    games = rows.select("match_id", "cohort").unique().sort("match_id")
    if (
        not games.schema["match_id"].is_integer()
        or any(games.null_count().row(0))
        or games["match_id"].n_unique() != len(games)
        or not games["cohort"].is_in(("original", "public")).all()
    ):
        raise ValueError("Each match needs one known cohort")
    return dict(games.iter_rows())


def _load_frames(root: Path, match: int, cohort: str) -> dict[str, np.ndarray]:
    path = root / "features" / cohort / str(match) / "frames.npz"
    frames = load_frames(path)
    if (
        not np.array_equal(frames["hero_feature_names"], HERO_FEATURES)
        or frames["heroes"].shape != (len(frames["times"]), 12, 12, len(HERO_FEATURES))
        or frames["hero_mask"].shape != frames["heroes"].shape
    ):
        raise ValueError("Incompatible archive feature order or dimensions")
    if "camp_mask" not in frames:
        raise ValueError("Expected map-v1 camp observations")
    if frames["match_id"].item() != match:
        raise ValueError("Frame archive match ID differs from selected match")
    if np.unique(frames["hero_ids"]).size != 2 * _HEROES_PER_TEAM or not all(
        np.count_nonzero(frames["team_nums"] == team) == _HEROES_PER_TEAM for team in (2, 3)
    ):
        raise ValueError("Expected six distinct heroes per team")
    # 档案按 [时间, 观察者, 目标, 特征] 排列。任一敌方血量或经济字段可用都意味着信息泄漏。
    enemy = frames["team_nums"][:, None] != frames["team_nums"][None, :]
    if frames["hero_mask"][:, enemy, 2:4].any():
        raise ValueError("Enemy health and economy must be masked")
    times = frames["times"]
    if not times.size or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected strictly increasing, finite replay times")
    return frames


def _clock_indices(clock: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Match timestamps within floating-point tolerance, without filling gaps."""
    if not clock.size:
        return np.full(queries.shape, -1, dtype=np.intp)
    indices = np.searchsorted(clock, queries - _TIME_ATOL).clip(max=clock.size - 1)
    return np.where(np.abs(clock[indices] - queries) <= _TIME_ATOL, indices, -1)


def _projection(xy: np.ndarray) -> np.ndarray:
    """Map observer-oriented XY to continuous col/row, with integer cell centers."""
    return (xy * np.array([1, -1], dtype=np.float32) + WORLD_HALF_EXTENT) * (
        GRID_SIZE / (2 * WORLD_HALF_EXTENT)
    ) - 0.5


def _hero_layers(
    grid: np.ndarray,
    valid: np.ndarray,
    xy: np.ndarray,
    heroes: np.ndarray,
    mask: np.ndarray,
    observer_located: np.ndarray,
) -> None:
    located = mask[..., :2].all(axis=-1) & (np.abs(xy) <= WORLD_HALF_EXTENT).all(axis=-1)
    dead = mask[..., _ALIVE] & (heroes[..., _ALIVE] == 0)
    own_alive = ~dead[:, :6]
    enemy_alive = ~dead[:, 6:]
    visible = heroes[:, 6:, _VISIBLE] == 1
    own_known = dead[:, :6] | located[:, :6]
    vis_known = dead[:, 6:] | mask[:, 6:, _VISIBLE]
    # 通道索引 8、9、10 分别统计己方、可见敌人和敌方旧点。死亡目标不进入任何一层。
    for layer, positions, location, present, known in (
        (8, xy[:, :6], located[:, :6], own_alive, own_known),
        (9, xy[:, 6:], located[:, 6:], enemy_alive & visible, vis_known),
        (10, xy[:, 6:], located[:, 6:], enemy_alive & ~visible, vis_known),
    ):
        known = known & observer_located[:, None]
        valid[:, layer] = (known & (~present | location)).any(axis=1)
        frame, slot = np.nonzero(known & present & location)
        col, row = np.floor(_projection(positions[frame, slot]) + 0.5).astype(np.intp).T
        # 同格可能有多名英雄。按格累加人数，不能用二值占位覆盖。
        np.add.at(
            grid[:, layer], (frame, row.clip(0, GRID_SIZE - 1), col.clip(0, GRID_SIZE - 1)), 1
        )


def _observation(
    frames: dict[str, np.ndarray],
    hero_id: int,
    frame: int,
    hero_map: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    window = slice_window(frames, hero_id, frame)
    ids = window["hero_ids"]
    # 分别按英雄编号固定两队槽位。排序前第 0 位是观察者，排序后用 observer_index 找回。
    order = np.r_[np.argsort(ids[:6]), 6 + np.argsort(ids[6:])]
    source = window["source_frame_indices"]
    frame_mask = source >= 0
    source_times = frames["times"][source.clip(min=0)]
    heroes = np.zeros((WINDOW_FRAMES, len(ids), len(HERO_FEATURES) + 1), dtype=np.float32)
    mask = np.zeros_like(heroes, dtype=bool)
    heroes[..., :-1] = window["heroes"][:, order]
    mask[..., :-1] = window["hero_mask"][:, order]
    # 把相对观察者的位移还原为本方视角的地图坐标。观察者位置未知时无法定位目标。
    xy = heroes[..., :2] + window["globals"][:, None, :2]
    location = mask[..., :2].all(axis=-1) & window["global_mask"][:, None, :2].all(axis=-1)
    mask[..., :2] = location[..., None]
    heroes[..., :2] = np.where(location[..., None], xy / WORLD_HALF_EXTENT, 0)

    mask[..., -1] = window["respawn_mask"][:, order]
    heroes[..., -1] = window["seconds_since_respawn"][:, order]

    base_grid, base_valid = render_grid(window, size=GRID_SIZE)
    grid = np.zeros((WINDOW_FRAMES, 11, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    grid[:, :8] = base_grid[:, :8]
    grid_mask = np.zeros(grid.shape[:2], dtype=bool)
    grid_mask[:, :8] = base_valid[:, :8]
    if hero_map:
        dead_observer = window["hero_mask"][:, 0, _ALIVE] & (window["heroes"][:, 0, _ALIVE] == 0)
        observer_located = window["global_mask"][:, :2].all(axis=-1) & (
            np.abs(window["globals"][:, :2]) <= WORLD_HALF_EXTENT
        ).all(axis=-1)
        _hero_layers(grid, grid_mask, xy, heroes, mask, observer_located & ~dead_observer)
    sample = {
        "heroes": heroes,
        "hero_mask": mask,
        "grid": grid,
        "grid_mask": grid_mask,
        "frame_mask": frame_mask,
        "observer_index": np.int64(np.flatnonzero(order == 0).item()),
    }
    return sample, ids[order], source_times


class _Trajectories:
    """One match of label-only positions on the state clock."""

    def __init__(self, path: Path, frames: dict[str, np.ndarray]):
        ids = frames["hero_ids"]
        # 回放中的真实坐标仅构造位置监督。编码器输入始终来自观察者能获得的窗口。
        states = pl.read_parquet(path, columns=["match_s", "hero_id", "x", "y", "is_alive"]).filter(
            pl.col("hero_id").is_in(ids.tolist()) & pl.col("match_s").is_finite()
        )
        time = states["match_s"].unique().sort()
        self.times = time.to_numpy()
        aligned = (
            pl.DataFrame({"match_s": time})
            .join(pl.DataFrame({"hero_id": ids}), how="cross")
            .join(states, on=["match_s", "hero_id"], how="left", validate="1:1")
            .sort("match_s", "hero_id")
        )
        slots = np.argsort(ids)
        self.slots = {hero: slot for slot, hero in enumerate(ids[slots])}
        self.xy = aligned.select("x", "y").to_numpy().astype(np.float32).reshape(-1, len(ids), 2)
        # Public life is shared across perspectives. The diagonal selects one value per hero.
        self.public_index = _clock_indices(frames["times"], self.times)
        public = self.public_index.clip(min=0)[:, None]
        alive = frames["heroes"][public, slots, slots, _ALIVE] == 1
        known = frames["hero_mask"][public, slots, slots, _ALIVE]
        raw_alive = aligned["is_alive"].fill_null(False).to_numpy().reshape(-1, len(ids))
        self.valid = (
            (self.public_index[:, None] >= 0)
            & known
            & alive
            & raw_alive
            & (np.abs(self.xy) <= WORLD_HALF_EXTENT).all(axis=-1)
        )

    def targets(self, anchor_times, enemy_ids, team, sample):
        # 以末 10 帧为预测起点，为每个敌人建立 5 个时距的标签和对应有效掩码。
        known = sample["hero_mask"][-_ANCHORS:, 6:, _VISIBLE]
        visible = known & (sample["heroes"][-_ANCHORS:, 6:, _VISIBLE] == 1)
        xy = np.zeros((_ANCHORS, _HEROES_PER_TEAM, len(HORIZONS), 2), dtype=np.float32)
        mask = np.zeros(xy.shape[:-1], dtype=bool)
        if self.times.size:
            steps = np.rint(np.asarray(HORIZONS) / FRAME_SECONDS).astype(np.intp)
            queries = anchor_times[:, None] + FRAME_SECONDS * np.arange(steps[-1] + 1)
            index = _clock_indices(self.times, queries)
            safe = index.clip(min=0)
            slots = [self.slots[hero] for hero in enemy_ids]
            valid = (index[..., None] >= 0) & self.valid[safe[..., None], slots]
            # Do not bridge a missing sample, death, or ambiguous off-cadence state.
            valid[:, 1:] &= (np.diff(index, axis=1) == 1)[..., None]
            valid[:, 1:] &= (np.diff(self.public_index[safe], axis=1) == 1)[..., None]
            # 从起点逐步检查到目标时刻，中途只要死亡或缺帧，该起点更远的标签也全部失效。
            connected = np.logical_and.accumulate(valid, axis=1)[:, steps].transpose(0, 2, 1)
            positions = self.xy[safe[:, steps, None], slots].transpose(0, 2, 1, 3)
            mask = connected & known[..., None]
            # 时距 0 只推断看不见的敌人，避免网络通过复制当前可见坐标完成任务。
            mask[..., 0] &= ~visible
            xy = np.where(mask[..., None], _projection(positions * (-1 if team == 3 else 1)), 0)
        return {"target_xy": xy, "target_mask": mask, "visible": visible}


class PretrainDataset(IterableDataset):
    """Stream one match at a time and shard whole matches across data workers.

    Create a new DataLoader iterator after setting the epoch. If using multiple
    workers, leave persistent_workers disabled to propagate epoch changes.
    """

    def __init__(
        self,
        root: Path,
        rows: pl.DataFrame,
        *,
        seed: int = 0,
        hero_map: bool = True,
        diagnostics: bool = False,
    ):
        splits = set(rows["split"])
        if splits not in (set(), {"train"}) and not (diagnostics and splits == {"validation"}):
            raise ValueError("Pretraining requires training matches unless validating diagnostics")
        self._games = _match_cohorts(rows)
        self._root = root
        self._seed = seed
        self._epoch = 0
        self._hero_map = hero_map

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self):
        games = tuple(self._games)
        rng = np.random.default_rng([self._seed, self._epoch])
        order = rng.permutation(len(games))
        worker = get_worker_info()
        if worker is not None:
            order = order[worker.id :: worker.num_workers]
        for i in order:
            yield from self._match_windows(games[i])

    def _match_windows(self, match: int):
        cohort = self._games[match]
        frames = _load_frames(self._root, match, cohort)
        times = frames["times"]
        # 先留足 60 帧历史，再每隔 5 秒选取窗口终点，降低相邻训练样本的重叠。
        first = times[0] + (WINDOW_FRAMES - 1) * FRAME_SECONDS
        cutoffs = np.arange(
            np.ceil((first - _TIME_ATOL) / _STRIDE_SECONDS) * _STRIDE_SECONDS,
            times[-1] + _TIME_ATOL,
            _STRIDE_SECONDS,
        )
        ends = _clock_indices(times, cutoffs)
        if not (ends >= 0).any():
            return
        labels = _Trajectories(self._root / "boon" / cohort / str(match) / "states.parquet", frames)
        rng = np.random.default_rng([self._seed, self._epoch, match])
        for frame in ends[ends >= 0]:
            # 每个终点从双方各抽一名观察者。种子包含场次与轮号，便于重现不同轮的视角。
            for team in (2, 3):
                roster = np.sort(frames["hero_ids"][frames["team_nums"] == team])
                observer = int(rng.choice(roster))
                sample, ids, source_times = _observation(frames, observer, frame, self._hero_map)
                yield sample | labels.targets(source_times[-_ANCHORS:], ids[6:], team, sample)


class DefenseDataset(Dataset):
    """Read the supplied fixed decisions in order, with one match cached."""

    def __init__(self, root: Path, rows: pl.DataFrame, *, hero_map: bool = True):
        self._games = _match_cohorts(rows)
        self._rows = rows.select(*SCORE_KEYS, "decision_s", "will_be_attacked").rows()
        self._root = root
        self._hero_map = hero_map
        self._cached = None

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        match, hero, frame, decision, label = self._rows[index]
        if self._cached is None or self._cached[0] != match:
            self._cached = (match, _load_frames(self._root, match, self._games[match]))
        _, frames = self._cached
        if not 0 <= frame < len(frames["times"]):
            raise IndexError(f"Frame index outside match clock: {frame}")
        if not np.isclose(frames["times"][frame], decision, atol=_TIME_ATOL, rtol=0):
            raise ValueError("Decision time differs from the selected frame")
        sample, _, _ = _observation(frames, hero, frame, self._hero_map)
        return sample | {
            "match_id": np.int64(match),
            "hero_id": np.int64(hero),
            "frame_index": np.int64(frame),
            "label": np.float32(label),
        }
