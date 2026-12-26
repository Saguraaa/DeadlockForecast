"""Additional Deadlock replay tables on the same clock as the hero states."""

from collections import Counter
from math import isfinite

import polars as pl
from boon import Demo

TEAMS = (2, 3)
LANES = (1, 4, 6)
TEAM_LANES = {(team, lane) for team in TEAMS for lane in LANES}
OBJECTIVE_IDS = {
    "guardian": {1: 1, 3: 4, 4: 6},
    "walker": {5: 1, 7: 4, 8: 6},
}


def sample_seconds(demo: Demo) -> pl.DataFrame:
    """Take the first replay tick at each whole second of the unpaused match."""
    start = demo.game_start_tick
    end = demo.game_over_tick
    if start is None or end is None or end <= start:
        raise ValueError("Replay is missing the game start or end tick")

    ticks = []
    times = []
    for tick in range(start, end + 1):
        seconds = demo.tick_to_match_seconds(tick)
        if seconds is None:
            raise ValueError("Replay is missing the match clock")
        if seconds >= len(ticks):
            ticks.append(tick)
            times.append(seconds)

    return pl.DataFrame(
        {"tick": ticks, "match_s": times},
        schema={
            "tick": pl.Int32,
            "match_s": pl.Float64,
        },
    )


def read_roster(demo: Demo) -> pl.DataFrame:
    roster = demo.players.select("hero_id", "team_num", "start_lane")
    teams = Counter(roster["team_num"])
    if teams != {2: 6, 3: 6} or roster["hero_id"].drop_nulls().n_unique() != 12:
        raise ValueError("Expected 12 distinct heroes across two teams of six")
    if any(lane not in LANES for lane in roster["start_lane"]):
        raise ValueError("Roster contains an unknown starting lane")
    return roster.sort("team_num", "start_lane", "hero_id")


def read_waves(troopers: pl.DataFrame, clock: pl.DataFrame) -> pl.DataFrame:
    waves = (
        troopers.filter((pl.col("trooper_type") == "trooper") & (pl.col("health") > 0))
        .join(clock, on="tick", how="inner")
        .select(
            "match_s", "team_num", "lane", "x", "y", "health", "max_health", "tick", "entity_id"
        )
        .sort("tick", "team_num", "lane", "entity_id")
    )
    valid = (
        pl.col("team_num").is_in(TEAMS)
        & pl.col("lane").is_in(LANES)
        & pl.col("x").is_finite()
        & pl.col("y").is_finite()
        & (pl.col("max_health") > 0)
    )
    if waves.is_empty() or waves.filter(~valid.fill_null(False)).height:
        raise ValueError("Expected live lane troopers with valid teams, lanes, coordinates and HP")
    if waves.select("tick", "entity_id").n_unique() != waves.height:
        raise ValueError("Duplicate lane trooper entity at a sampled tick")
    return waves


def summary_times(demo: Demo) -> dict[tuple[str, int, int], int | None]:
    summary = demo.summary()["objectives"].select("team", "team_objective_id", "destroyed_time_s")
    keys_by_id = {
        objective_id: (kind, lane)
        for kind, by_id in OBJECTIVE_IDS.items()
        for objective_id, lane in by_id.items()
    }
    result = {}
    for team, objective_id, seconds in summary.iter_rows():
        if objective_id in keys_by_id:
            kind, lane = keys_by_id[objective_id]
            key = (kind, team + 2, lane)
            if key in result:
                raise ValueError(f"Duplicate summary row for {key}")
            result[key] = seconds or None
    return result


def read_buildings(demo: Demo, troopers: pl.DataFrame) -> pl.DataFrame:
    # 守卫和四足来自不同实体表，分别用末次存活和首次归零记录核对比赛摘要中的摧毁时间。
    guardians = troopers.filter(pl.col("trooper_type") == "trooper_boss")
    walkers = demo.objectives.filter(pl.col("objective_type") == "walker")
    summary = summary_times(demo)
    buildings = []
    for kind, entities in (("guardian", guardians), ("walker", walkers)):
        groups = entities.sort("tick").partition_by("team_num", "lane", as_dict=True)
        if groups.keys() != TEAM_LANES:
            raise ValueError(f"Unexpected {kind} team and lane combinations: {sorted(groups)}")
        for (team, lane), rows in groups.items():
            key = (kind, team, lane)
            if rows["entity_id"].n_unique() != 1 or rows.select("x", "y").n_unique() != 1:
                raise ValueError(f"Expected a fixed entity and coordinates for {key}")
            x, y, entity_id = rows.select("x", "y", "entity_id").row(0)
            if entity_id is None or x is None or y is None or not (isfinite(x) and isfinite(y)):
                raise ValueError(f"Missing entity or invalid coordinates for {key}")
            expected = summary.get(key)
            if kind == "guardian":
                alive_tick = rows.filter(pl.col("health") > 0)["tick"].max()
                if alive_tick is None:
                    raise ValueError(f"Never observed {key} alive")
                if expected is None:
                    matches = alive_tick == demo.game_over_tick
                else:
                    last_alive_s = demo.tick_to_match_seconds(alive_tick)
                    matches = expected - 1 <= last_alive_s < expected + 1
                destroyed_s = expected
            else:
                destroyed_tick = rows.filter(
                    (pl.col("health") == 0)
                    & pl.col("tick").is_between(demo.game_start_tick, demo.game_over_tick)
                )["tick"].min()
                destroyed_s = (
                    demo.tick_to_match_seconds(destroyed_tick)
                    if destroyed_tick is not None
                    else None
                )
                if expected is None or destroyed_s is None:
                    matches = expected == destroyed_s
                else:
                    # The zero-health update can land exactly at the end of the summary second.
                    matches = expected <= destroyed_s <= expected + 1
            if not matches:
                raise ValueError(
                    f"Snapshot and objective summary disagree for {key} at {expected}s"
                )
            buildings.append((team, lane, kind, x, y, destroyed_s, entity_id))
    return pl.DataFrame(
        buildings,
        orient="row",
        schema={
            "team_num": pl.Int64,
            "lane": pl.Int64,
            "kind": pl.String,
            "x": pl.Float32,
            "y": pl.Float32,
            "destroyed_s": pl.Float64,
            "entity_id": pl.Int32,
        },
    ).sort("team_num", "lane", "kind")


def sample_ticks(demo):
    """First tick at each half-second of play, ignoring pauses."""
    # 以未暂停的比赛时钟跨过半秒边界为准，避免回放暂停期间重复采样。
    ticks = []
    for tick in range(demo.game_start_tick, demo.game_over_tick + 1):
        if demo.tick_to_match_seconds(tick) >= len(ticks) / 2:
            ticks.append(tick)
    return ticks
