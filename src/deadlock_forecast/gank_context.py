"""Spatial replay context for offline Gank annotation."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import floor, hypot

import polars as pl

Point = tuple[float, float]


@dataclass(frozen=True)
class GankRules:
    # 这些时间、距离和伤害阈值供离线标注使用，与桌面端按预测分数触发的提醒阈值相互独立。
    pair_gap_s: float = 8.0
    join_s: float = 6.0
    position_age_s: float = 0.75
    arrival_lookback_s: float = 8.0
    arrival_history_s: float = 12.0
    lane_radius: float = 750.0
    jungle_radius: float = 1050.0
    lane_margin: float = 250.0
    wave_radius: float = 700.0
    guardian_radius: float = 900.0
    arrival_distance: float = 1450.0
    fight_radius: float = 1800.0
    fight_window_s: float = 7.0
    fight_contact_ratio: float = 0.05
    threat_window_s: float = 10.0
    threat_ratio: float = 0.28
    group_threat_ratio: float = 0.20
    contributor_ratio: float = 0.05
    poke_ratio: float = 0.08
    danger_health_ratio: float = 0.22
    death_grace_s: float = 1.0

    def __post_init__(self):
        if any(value <= 0 for value in vars(self).values()):
            raise ValueError("Gank rule thresholds must be positive")
        if not self.wave_radius <= self.lane_radius < self.jungle_radius:
            raise ValueError("Expected wave_radius <= lane_radius < jungle_radius")
        if (
            not 0
            < self.contributor_ratio
            <= self.poke_ratio
            < self.group_threat_ratio
            <= self.threat_ratio
            <= 1
        ):
            raise ValueError("Expected contributor <= poke < group threat <= threat <= 1")
        if self.danger_health_ratio > 1 or self.fight_contact_ratio > 1:
            raise ValueError("Health and contact ratios must be <= 1")
        if self.arrival_history_s < self.arrival_lookback_s:
            raise ValueError("Expected arrival_history_s >= arrival_lookback_s")


@dataclass(frozen=True)
class State:
    xy: Point
    health: int
    max_health: int


@dataclass(frozen=True)
class LanePosition:
    lane: int | None = None
    jungle: bool = False


@dataclass(frozen=True)
class Guardian:
    team: int
    lane: int
    xy: Point
    destroyed_s: float | None

    def alive_at(self, second: float) -> bool:
        return self.destroyed_s is None or second < self.destroyed_s


class ReplayContext:
    def __init__(
        self,
        roster: pl.DataFrame,
        states: pl.DataFrame,
        waves: pl.DataFrame,
        buildings: pl.DataFrame,
        rules: GankRules,
    ):
        self.rules = rules
        self.teams = {}
        self.start_lanes = {}
        for hero, team, lane in roster.select("hero_id", "team_num", "start_lane").iter_rows():
            self.teams[hero] = team
            self.start_lanes[hero] = lane
        self.state_ticks = defaultdict(list)
        self.states = defaultdict(list)
        state_columns = ("tick", "match_s", "hero_id", "x", "y", "health", "max_health")
        for tick, time, hero, x, y, health, maximum in (
            states.filter(pl.col("is_alive"))
            .select(*state_columns)
            .drop_nulls()
            .sort("tick")
            .iter_rows()
        ):
            if maximum > 0:
                self.state_ticks[hero].append(tick)
                self.states[hero].append((time, State((x, y), health, maximum)))
        self.guardians = [
            Guardian(team, lane, (x, y), destroyed)
            for team, lane, x, y, destroyed in buildings.filter(pl.col("kind") == "guardian")
            .select("team_num", "lane", "x", "y", "destroyed_s")
            .iter_rows()
        ]
        self.wave_seconds = defaultdict(list)
        self.lane_cells = defaultdict(list)
        self.cell_size = self.rules.jungle_radius
        route_size = 160.0
        wave_columns = ("match_s", "lane", "x", "y", "health")
        route = set()
        for time, lane, x, y, _ in waves.select(*wave_columns).drop_nulls().iter_rows():
            self.wave_seconds[floor(time)].append((lane, (x, y)))
            route.add((lane, floor(x / route_size), floor(y / route_size)))
        for lane, column, row in sorted(route):
            point = ((column + 0.5) * route_size, (row + 0.5) * route_size)
            self.lane_cells[self._cell(point)].append((lane, point))
        self.map_lanes = {lane for lane, _, _ in route}

    def state(self, hero: int, tick: int, second: float) -> State | None:
        # 只读取指定 tick 及以前的最近状态。位置记录过旧时保留未知，避免跨越观测空缺。
        i = bisect_right(self.state_ticks[hero], tick) - 1
        if i >= 0:
            sample_s, state = self.states[hero][i]
            if 0 <= second - sample_s <= self.rules.position_age_s:
                return state
        return None

    def previous_state(self, hero: int, second: float) -> tuple[int, State] | None:
        samples = self.states[hero]
        i = bisect_right(samples, second, key=lambda sample: sample[0]) - 1
        if i >= 0:
            sample_s, state = samples[i]
            if second - sample_s <= self.rules.position_age_s:
                return self.state_ticks[hero][i], state
        return None

    def _cell(self, point: Point) -> tuple[int, int]:
        return floor(point[0] / self.cell_size), floor(point[1] / self.cell_size)

    def lane_position(self, state: State | None, second: float) -> LanePosition:
        if state is None or len(self.map_lanes) < 3:
            return LanePosition()
        point = state.xy
        sec = floor(second)
        local = self.wave_seconds.get(sec, ())
        distances = {}
        active = set()
        # 优先用附近兵线和存活守卫定位。如果无法唯一确定所在路线，再比较到各条路线的距离。
        for lane, unit in local:
            distance = hypot(point[0] - unit[0], point[1] - unit[1])
            if distance <= self.rules.wave_radius:
                distances[lane] = min(distances.get(lane, float("inf")), distance)
                active.add(lane)
        for guardian in self.guardians:
            if guardian.alive_at(second):
                distance = hypot(point[0] - guardian.xy[0], point[1] - guardian.xy[1])
                if distance <= self.rules.guardian_radius:
                    distances[guardian.lane] = min(
                        distances.get(guardian.lane, float("inf")), distance
                    )
                    active.add(guardian.lane)
        if len(active) == 1:
            return LanePosition(next(iter(active)))
        column, row = self._cell(point)
        for x in range(column - 1, column + 2):
            for y in range(row - 1, row + 2):
                for lane, unit in self.lane_cells.get((x, y), ()):
                    distance = hypot(point[0] - unit[0], point[1] - unit[1])
                    distances[lane] = min(distances.get(lane, float("inf")), distance)
        closest = sorted(distances, key=distances.__getitem__)
        if not closest or distances[closest[0]] >= self.rules.jungle_radius:
            return LanePosition(jungle=bool(local))
        lane = closest[0]
        tied = len(closest) > 1 and distances[closest[1]] - distances[lane] < self.rules.lane_margin
        if distances[lane] <= self.rules.lane_radius and not tied:
            return LanePosition(lane)
        return LanePosition()

    def guardian_status(self, team: int, lane: int, second: float) -> bool | None:
        for guardian in self.guardians:
            if guardian.team == team and guardian.lane == lane:
                return guardian.alive_at(second)
        return None
