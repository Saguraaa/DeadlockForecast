"""Build per-player hero observations from replay-time information."""

import numpy as np
import polars as pl

HERO_FEATURES = (
    "relative_x",
    "relative_y",
    "health_fraction",
    "relative_economy",
    "is_enemy",
    "is_alive",
    "is_visible",
    "seconds_since_seen",
    "hero_id",
)

_MAP_ORIGIN = 127
_MAP_UNIT = 84.32
_TICKS_PER_SECOND = 64
_ALIVE = HERO_FEATURES.index("is_alive")
_VISIBLE = HERO_FEATURES.index("is_visible")
_AGE = HERO_FEATURES.index("seconds_since_seen")


def _most_recent(condition: np.ndarray) -> np.ndarray:
    """Last matching frame through the current frame, or -1 before the first."""
    index = np.arange(len(condition))[:, None]
    return np.maximum.accumulate(np.where(condition, index, -1), axis=0)


def _life_clock(times, hero_ids, alive, known, kills):
    """Resolve public deaths and confirmed respawns without reading HP or positions."""
    killed = np.zeros_like(known)
    if kills is not None:
        slots = {hero: slot for slot, hero in enumerate(hero_ids)}
        for when, victim in kills.select("match_s", "victim_hero_id").iter_rows():
            if victim not in slots or when is None or not np.isfinite(when):
                continue
            # 击杀只从不早于事件时刻的首帧生效。缺行不会产生死亡，已确认死亡则保留到重新确认存活。
            frame = np.searchsorted(times, when)
            if frame < len(times):
                killed[frame, slots[victim]] = True

    # Boon can keep reporting the killed entity as alive for several more frames.
    # Do not accept the uninterrupted True run containing a kill as a respawn.
    up = known & (alive == 1)
    confirmed = up & (_most_recent(killed) <= _most_recent(~up))
    last_death = _most_recent(killed | (known & ~up))
    dead = last_death > _most_recent(confirmed)
    # An ordinary gap never creates a death or a new life. Only confirmed deaths
    # persist through missing entity rows. Initial spawn has no respawn clock.
    returned = np.zeros_like(known)
    returned[1:] = dead[:-1] & confirmed[1:]
    spawn = _most_recent(returned)
    return dead, np.where(spawn > last_death, spawn, -1)


def apply_public_life(times, hero_ids, teams, heroes, valid, self_xy, self_mask, kills, sightings):
    """Correct freshly built or v1 arrays in place. Return two [time, hero] arrays.

    The v1 self diagonal stores the sampled states.is_alive with its original
    missingness. It is the only cross-perspective field used as public input.
    """
    slots = np.arange(len(hero_ids))
    known = valid[:, slots, slots, _ALIVE]
    alive = heroes[:, slots, slots, _ALIVE]
    # 把双方公开的生死状态同步给所有观察者，血量和经济仍按各自阵营隔离。
    dead, spawn = _life_clock(times, hero_ids, alive, known, kills)
    heroes[..., _ALIVE] = ((alive == 1) & known & ~dead)[:, None, :]
    valid[..., _ALIVE] = (known | dead)[:, None, :]
    self_xy[dead] = 0
    self_mask[dead] = False
    # Both a dead target and a dead relative-coordinate origin invalidate XY.
    valid[..., :2] &= ~(dead[:, :, None] | dead[:, None, :])[..., None]
    valid[..., _AGE] &= ~dead[:, None, :]
    heroes[..., _VISIBLE] *= ~dead[:, None, :]
    valid[..., _VISIBLE] |= dead[:, None, :]

    # A team can see a minimap icon even if every observer lacks a valid XY.
    # Conversely, a hidden last_seen alone cannot restart tracking after death.
    sight = _most_recent(sightings & ~dead)
    since_sight = times[:, None] - times[sight.clip(min=0)]
    for team in (2, 3):
        observers = np.flatnonzero(teams == team)
        opponents = np.flatnonzero(teams != team)
        current = spawn[:, opponents]
        for observer in observers:
            visible = heroes[:, observer, opponents, _VISIBLE] == 1
            # Only use a previous point whose clock is at least as recent as
            # the last valid sighting in this life. Reject ambiguous old ticks.
            recent = valid[:, observer, opponents, _AGE] & (
                heroes[:, observer, opponents, _AGE] <= since_sight[:, opponents]
            )
            fresh = np.where(visible, sightings[:, opponents], recent)
            # 重生后须先有本次生命的有效露头记录，才能重新使用最后可见位置与消失时长。
            allowed = (current < 0) | ((sight[:, opponents] >= current) & fresh)
            valid[:, observer, opponents, :2] &= allowed[..., None]
            valid[:, observer, opponents, _AGE] &= allowed
    heroes[..., :2] = np.where(valid[..., :2], heroes[..., :2], 0)
    heroes[..., _AGE] = np.where(valid[..., _AGE], heroes[..., _AGE], 0)
    respawn_mask = (spawn >= 0) & known
    elapsed = np.where(respawn_mask, times[:, None] - times[spawn.clip(min=0)], 0)
    return elapsed.astype(np.float32), respawn_mask


def _numbers(rows: pl.DataFrame, *columns: str) -> np.ndarray:
    return rows.select(pl.col(*columns).cast(pl.Float64)).to_numpy()


def _seen_times(times: np.ndarray, ticks: np.ndarray, seen_ticks: np.ndarray) -> np.ndarray:
    """Resolve exact or interpolated game times using only elapsed frames."""
    observed = np.isfinite(ticks) & (ticks >= 0) & (ticks == np.floor(ticks))
    lower = np.min(np.where(observed, ticks, np.inf), axis=1)
    upper = np.max(np.where(observed, ticks, -np.inf), axis=1)
    consistent = (lower == upper) & (~np.isfinite(ticks) | observed).all(axis=1)
    running_max = np.maximum.accumulate(np.r_[-np.inf, np.where(consistent, lower, -np.inf)])
    frame_indices = np.flatnonzero(consistent & (lower > running_max[:-1]))
    frame_ticks = lower[frame_indices]

    result = np.full(seen_ticks.shape, np.nan)
    if not frame_ticks.size:
        return result

    right = np.searchsorted(frame_ticks, seen_ticks)
    right_slot = np.minimum(right, frame_ticks.size - 1)
    right_frame = frame_indices[right_slot]
    causal = (right < frame_ticks.size) & (right_frame <= np.arange(times.size)[:, None])
    exact = causal & (frame_ticks[right_slot] == seen_ticks)
    result[exact] = times[right_frame[exact]]

    left_slot = np.maximum(right_slot - 1, 0)
    left_frame = frame_indices[left_slot]
    tick_span = (frame_ticks[right_slot] - frame_ticks[left_slot]) / _TICKS_PER_SECOND
    interval = (
        causal
        & ~exact
        & (right_frame == left_frame + 1)
        & (seen_ticks > frame_ticks[left_slot])
        & (seen_ticks == np.floor(seen_ticks))
        & np.isclose(times[right_frame] - times[left_frame], tick_span, rtol=0, atol=1e-9)
    )
    result[interval] = (
        times[left_frame[interval]]
        + (seen_ticks[interval] - frame_ticks[left_slot[interval]]) / _TICKS_PER_SECOND
    )
    return result


def build_hero_observations(
    roster: pl.DataFrame,
    states: pl.DataFrame,
    minimap: pl.DataFrame,
    times: np.ndarray,
    hero_ids: np.ndarray,
    *,
    economy: pl.DataFrame | None = None,
    kills: pl.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the four original tensors plus public respawn seconds and validity."""
    times = np.asarray(times, dtype=np.float64)
    hero_ids = np.asarray(hero_ids)
    ordered = roster.select("team_num", "hero_id").sort("team_num", "hero_id")
    teams = ordered["team_num"].to_numpy()
    if (
        hero_ids.shape != (12,)
        or np.unique(hero_ids).size != 12
        or not np.array_equal(hero_ids, ordered["hero_id"].to_numpy())
        or np.count_nonzero(teams == 2) != 6
        or np.count_nonzero(teams == 3) != 6
    ):
        raise ValueError("Expected 12 unique hero IDs sorted by team and hero ID")
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected strictly increasing, finite replay times")

    frames = pl.DataFrame({"match_s": times, "frame": np.arange(times.size)})
    slots = pl.DataFrame({"hero_id": hero_ids.astype(np.int64), "slot": np.arange(12)})
    grid = frames.join(slots, how="cross")
    own = grid.join(
        states.select("match_s", "hero_id", "x", "y", "health", "max_health", "is_alive").cast(
            {"match_s": pl.Float64, "hero_id": pl.Int64}
        ),
        on=["match_s", "hero_id"],
        how="left",
        validate="1:1",
    ).sort("frame", "slot")
    xy = _numbers(own, "x", "y").reshape(-1, 12, 2)
    health, max_health, alive = _numbers(own, "health", "max_health", "is_alive").T.reshape(
        3, -1, 12
    )
    known_alive = np.isfinite(alive)
    own_xy_valid = np.isfinite(xy).all(axis=-1) & (alive == 1)
    own_health_valid = (
        known_alive & np.isfinite(health) & np.isfinite(max_health) & (max_health > 0)
    )
    health_fraction = np.divide(
        health, max_health, out=np.zeros_like(health), where=own_health_valid
    ).clip(0, 1)
    # 对第 3 队同时反转 X、Y，使两队都从己方基地朝敌方基地观察地图。
    direction = np.where(teams == 3, -1, 1)
    self_xy = np.where(own_xy_valid[..., None], xy * direction[None, :, None], 0)
    self_xy_valid = np.broadcast_to(own_xy_valid[..., None], self_xy.shape).copy()

    souls = None
    if economy is not None:
        samples = grid.join(
            economy.select("match_s", "hero_id", "souls").cast(
                {"match_s": pl.Float64, "hero_id": pl.Int64}
            ),
            on=["match_s", "hero_id"],
            how="left",
            validate="1:1",
        ).sort("frame", "slot")
        souls = _numbers(samples, "souls").reshape(-1, 12)

    heroes = np.zeros((times.size, 12, 12, len(HERO_FEATURES)), dtype=np.float32)
    valid = np.zeros_like(heroes, dtype=bool)
    sightings = np.zeros_like(known_alive)
    enemies = teams[:, None] != teams[None, :]
    heroes[..., 4] = enemies
    heroes[..., 8] = hero_ids
    valid[..., 4] = valid[..., 8] = True

    for team in (2, 3):
        allies = np.flatnonzero(teams == team)
        opponents = np.flatnonzero(teams != team)
        map_grid = frames.join(slots.filter(pl.col("slot").is_in(opponents.tolist())), how="cross")
        observations = map_grid.join(
            minimap.filter((pl.col("observer_team") == team) & (pl.col("target_team") != team))
            .select(
                "match_s",
                pl.col("target_hero_id").alias("hero_id"),
                "tick",
                "visible_on_map",
                "map_x",
                "map_y",
                "last_seen_tick",
                "last_seen_x",
                "last_seen_y",
            )
            .cast({"match_s": pl.Float64, "hero_id": pl.Int64}),
            on=["match_s", "hero_id"],
            how="left",
            validate="1:1",
        ).sort("frame", "slot")
        tick, shown, map_x, map_y, seen_tick, seen_x, seen_y = _numbers(
            observations,
            "tick",
            "visible_on_map",
            "map_x",
            "map_y",
            "last_seen_tick",
            "last_seen_x",
            "last_seen_y",
        ).T.reshape(7, -1, opponents.size)
        visible = shown == 1
        # 敌人隐藏时只能使用当时已经记录的最后可见点，不能从全局状态表补坐标。
        previous = (
            (shown == 0)
            & np.isfinite(tick)
            & (tick == np.floor(tick))
            & (seen_tick >= 0)
            & (seen_tick <= tick)
            & (seen_tick == np.floor(seen_tick))
        )
        icon = np.stack(
            (np.where(visible, map_x, seen_x), np.where(visible, map_y, seen_y)), axis=-1
        )
        icon_valid = (visible | previous) & (
            (icon >= 0) & (icon <= 255) & (icon == np.floor(icon))
        ).all(axis=-1)
        sightings[:, opponents] = visible & icon_valid
        enemy_xy = (icon - _MAP_ORIGIN) * _MAP_UNIT
        seen_times = _seen_times(times, tick, seen_tick)
        age_valid = visible | (previous & icon_valid & np.isfinite(seen_times))
        age = np.where(previous & age_valid, times[:, None] - seen_times, 0)

        if souls is not None:
            target_souls = souls[:, allies]
            # 以己方六人的平均经济为基准。任一队友数据缺失时，该帧不计算队内相对经济。
            economy_valid = (np.isfinite(target_souls) & (target_souls >= 0)).all(axis=1)
            mean_souls = target_souls.mean(axis=1, keepdims=True)
            relative_souls = (target_souls - mean_souls) / np.maximum(mean_souls, 1)

        for observer in allies:
            # No omniscient states are accessed for opponents of this observer.
            for targets, positions, position_valid in (
                (allies, xy[:, allies], own_xy_valid[:, allies]),
                (opponents, enemy_xy, icon_valid),
            ):
                relative_valid = own_xy_valid[:, observer, None] & position_valid
                relative = (positions - xy[:, observer, None]) * direction[observer]
                heroes[:, observer, targets, :2] = np.where(relative_valid[..., None], relative, 0)
                valid[:, observer, targets, :2] = relative_valid[..., None]

            heroes[:, observer, allies, 2] = health_fraction[:, allies]
            valid[:, observer, allies, 2] = own_health_valid[:, allies]
            heroes[:, observer, allies, 5] = np.where(known_alive[:, allies], alive[:, allies], 0)
            valid[:, observer, allies, 5] = known_alive[:, allies]
            heroes[:, observer, allies, 6] = own_xy_valid[:, allies]
            valid[:, observer, allies, 6] = (alive[:, allies] == 0) | own_xy_valid[:, allies]
            valid[:, observer, allies, 7] = own_xy_valid[:, allies]
            heroes[:, observer, opponents, 6] = visible
            valid[:, observer, opponents, 6] = np.isfinite(shown)
            heroes[:, observer, opponents, 7] = age
            valid[:, observer, opponents, 7] = age_valid

            if souls is not None:
                heroes[:, observer, allies, 3] = np.where(economy_valid[:, None], relative_souls, 0)
                valid[:, observer, allies, 3] = economy_valid[:, None]

    elapsed, respawn_mask = apply_public_life(
        times, hero_ids, teams, heroes, valid, self_xy, self_xy_valid, kills, sightings
    )
    return heroes, valid, self_xy.astype(np.float32), self_xy_valid, elapsed, respawn_mask
