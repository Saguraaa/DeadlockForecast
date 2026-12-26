"""Lossless sparse replay observations for fine-tuning the final ST block."""

import numpy as np
import polars as pl
import torch

from .map_features import MAX_CAMPS
from .replay_windows import FRAME_SECONDS, WINDOW_FRAMES
from .st_data import _TIME_ATOL, GRID_SIZE, _load_frames, _match_cohorts, _observation
from .st_model import STEncoder

# Waves, landmarks and camps are binary. Only the hero layers store counts.
_GRID_CHANNELS = 11
_LAYERS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10)
_CAPACITY = np.array([3, 3, 3, 3, 3, 3, MAX_CAMPS, 6, 6, 6])
_MAX_COUNT = np.where(np.asarray(_LAYERS) < 8, 1, 6)
_SLOTS = np.r_[0, _CAPACITY.cumsum()]
_CELLS = GRID_SIZE**2


def _source_indices(times, ends):
    offsets = FRAME_SECONDS * np.arange(WINDOW_FRAMES - 1, -1, -1)
    target = times[ends, None] - offsets
    # A target is at or before its own decision. Strictly increasing times make
    # the unrestricted search equivalent to searching only through that decision.
    source = np.searchsorted(times, target, side="right") - 1
    observed = (source >= 0) & (target - times[source.clip(min=0)] < FRAME_SECONDS)
    return np.where(observed, source, -1)


def _load_clock(root, match, cohort):
    path = root / "features" / cohort / str(match) / "frames.npz"
    with np.load(path, allow_pickle=False) as archive:
        return archive["times"]


def _decisions(times, rows):
    ends = rows["frame_index"].to_numpy().astype(np.intp, copy=False)
    if (ends < 0).any() or (ends >= len(times)).any():
        raise IndexError("Frame index outside match clock")
    if not np.isclose(times[ends], rows["decision_s"].to_numpy(), atol=_TIME_ATOL, rtol=0).all():
        raise ValueError("Decision time differs from the selected frame")
    return _source_indices(times, ends)


def _pack_grid(grid, frames):
    """Store each occupied cell once, including its exact hero count."""
    selected = grid[frames[:, None], _LAYERS]
    occupied = np.flatnonzero(selected != 0)
    frame, layer, y, x = np.unravel_index(occupied, selected.shape)
    counts = selected[frame, layer, y, x]
    group = frame * len(_LAYERS) + layer
    _, first, size = np.unique(group, return_index=True, return_counts=True)
    within = np.arange(len(frame)) - np.repeat(first, size)
    if (within >= _CAPACITY[layer]).any():
        raise ValueError("Observation exceeds the sparse grid layer capacity")
    if (counts < 1).any() or (counts > _MAX_COUNT[layer]).any() or (counts % 1).any():
        raise ValueError("Sparse grid must contain integer occupancy counts")
    packed = np.zeros((len(frames), int(_SLOTS[-1])), dtype=np.int16)
    # 用一个整数保存格内数量和位置。除以 4096 的商为数量，余数为格子编号，零表示空槽。
    packed[frame, _SLOTS[layer] + within] = (counts * _CELLS + y * GRID_SIZE + x).astype(np.int16)
    return packed


class _FrameCache:
    def __init__(self, size, decisions, device):
        self.device = torch.device(device)
        self.heroes = torch.empty((size, 12, 10), dtype=torch.float32, device="cpu")
        self.hero_mask = torch.empty_like(self.heroes, dtype=torch.bool)
        self.grid_mask = torch.empty((size, _GRID_CHANNELS), dtype=torch.bool, device="cpu")
        self.grid_cells = torch.empty((size, int(_SLOTS[-1])), dtype=torch.int16, device="cpu")
        self.sources = torch.empty((decisions, WINDOW_FRAMES), dtype=torch.int32, device="cpu")
        self.observers = torch.empty(decisions, dtype=torch.int64, device="cpu")
        self.layers = torch.from_numpy(np.repeat(_LAYERS, _CAPACITY)).to(self.device)
        # Give each padding slot a distinct address on disabled camp-clear layer 7.
        # Cell (0, 0) on layer 0 is a valid wave location.
        self.padding = 7 * _CELLS + torch.arange(int(_SLOTS[-1]), device=device)
        self.heroes[0].zero_()
        self.hero_mask[0].zero_()
        self.grid_mask[0].zero_()
        self.grid_cells[0].zero_()

    def _gather(self, table, source):
        """Transfer only the requested batch from the sparse CPU cache."""
        cuda = self.device.type == "cuda"
        rows = torch.empty(
            (source.numel(), *table.shape[1:]), dtype=table.dtype, device="cpu", pin_memory=cuda
        )
        torch.index_select(table, 0, source.reshape(-1), out=rows)
        return rows.view(source.shape + table.shape[1:]).to(self.device, non_blocking=cuda)

    def _store_observer(self, frames, hero, sources, offset):
        times = frames["times"]
        # 从末端向前覆盖尚未缓存的帧。同一观察者的重叠窗口只保存一份公共帧。
        remaining = np.ones(len(sources), dtype=bool)
        while remaining.any():
            end = sources[np.flatnonzero(remaining)[-1]]
            sample, _, observed_times = _observation(frames, hero, int(end), True)
            observed = np.searchsorted(times, observed_times)
            slots = np.searchsorted(sources, observed).clip(max=len(sources) - 1)
            take = sample["frame_mask"] & (sources[slots] == observed) & remaining[slots]
            _, first = np.unique(slots[take], return_index=True)
            take = np.flatnonzero(take)[first]
            selected = slots[take]
            if not selected.size:
                raise RuntimeError("Observation did not cover any outstanding source frame")
            index = torch.from_numpy(selected + offset)
            self.heroes.index_copy_(0, index, torch.from_numpy(sample["heroes"][take]))
            self.hero_mask.index_copy_(0, index, torch.from_numpy(sample["hero_mask"][take]))
            self.grid_mask.index_copy_(0, index, torch.from_numpy(sample["grid_mask"][take]))
            cells = _pack_grid(sample["grid"], take)
            self.grid_cells.index_copy_(0, index, torch.from_numpy(cells))
            remaining[selected] = False
        return int(sample["observer_index"])

    def _rows(self, indices):
        if indices.ndim != 1 or indices.device.type != "cpu" or indices.dtype != torch.int64:
            raise ValueError("Batch indices must be a one-dimensional CPU int64 tensor")
        return self.sources[indices], self._gather(self.observers, indices)

    def _inputs(self, source):
        packed = self._gather(self.grid_cells, source).long()
        # 根据格子编号和通道恢复稠密地图。填充槽写入已禁用的清营时间通道，避免覆盖有效格子。
        locations = torch.where(
            packed == 0, self.padding, packed.remainder(_CELLS) + self.layers * _CELLS
        )
        grid = torch.zeros(
            (*source.shape, _GRID_CHANNELS * _CELLS), dtype=torch.float32, device=self.device
        )
        grid.scatter_(-1, locations, packed.div(_CELLS, rounding_mode="floor").float())
        return {
            "heroes": self._gather(self.heroes, source),
            "hero_mask": self._gather(self.hero_mask, source),
            "grid": grid.unflatten(-1, (_GRID_CHANNELS, GRID_SIZE, GRID_SIZE)),
            "grid_mask": self._gather(self.grid_mask, source),
            "frame_mask": (source != 0).to(self.device, non_blocking=True),
        }

    def batch(self, indices):
        """Reconstruct complete observations in the requested decision order."""
        source, observer = self._rows(indices)
        return self._inputs(source) | {"observer_index": observer}

    def projected(self, indices, encoder: STEncoder):
        """Project distinct observations once per batch, then restore each window."""
        source, observer = self._rows(indices)
        # 逐帧卷积和英雄投影不依赖窗口起点。先处理去重后的帧，重建窗口后再做时间注意力。
        distinct, inverse = source.unique(return_inverse=True)
        inverse = inverse.to(self.device, non_blocking=True)
        tokens, bias = encoder.frame_inputs(self._inputs(distinct.unsqueeze(0)))
        return (
            tokens[0, inverse],
            bias[0, inverse],
            (source != 0).to(self.device, non_blocking=True),
            observer,
        )


def build_cache(root, rows: pl.DataFrame, *, device, progress) -> _FrameCache:
    """Keep only required source observations in host memory."""
    cohorts = _match_cohorts(rows)
    decisions = rows.select("match_id", "hero_id", "frame_index", "decision_s").with_row_index()
    # Precompute the storage size with clocks alone. The full replay archives
    # are then decoded once each, with one observer's indices in host memory.
    # 缓存第 0 行保留给缺帧，真实回放的第 0 帧也会分配非零索引。
    size = 1
    for (match,), game in decisions.group_by("match_id"):
        times = _load_clock(root, match, cohorts[match])
        for observer in game.partition_by("hero_id"):
            needed = np.unique(_decisions(times, observer))
            size += np.count_nonzero(needed >= 0)
    if size > np.iinfo(np.int32).max:
        raise ValueError("Too many source frames for the compact cache")

    cache = _FrameCache(size, len(decisions), device)
    offset = 1
    processed = 0
    for (match,), game in decisions.group_by("match_id"):
        frames = _load_frames(root, match, cohorts[match])
        # 同一场的不同玩家能看到的信息可能不同，只在同一个观察者的窗口之间共享帧。
        for (hero,), observer in game.group_by("hero_id"):
            needed = _decisions(frames["times"], observer)
            sources, ids = np.unique(needed, return_inverse=True)
            if sources[0] == -1:
                sources = sources[1:]
                lookup = np.r_[0, np.arange(offset, offset + len(sources), dtype=np.int32)]
            else:
                lookup = np.arange(offset, offset + len(sources), dtype=np.int32)
            observer_index = cache._store_observer(frames, hero, sources, offset)
            index = torch.from_numpy(observer["index"].to_numpy().astype(np.int64))
            cache.sources.index_copy_(0, index, torch.from_numpy(lookup[ids].reshape(needed.shape)))
            cache.observers[index] = observer_index
            offset += len(sources)
        processed += len(game)
        if progress is not None:
            progress(match_id=match, processed=processed, total=len(decisions))
    if offset != size:
        raise RuntimeError("Replay source count changed while building the cache")
    return cache
