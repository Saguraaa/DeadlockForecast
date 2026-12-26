"""Turn replay damage into auditable offline Deadlock Gank candidates."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from math import dist, floor

import polars as pl

from .gank_context import GankRules, LanePosition, Point, ReplayContext, State

EVENT_SCHEMA = {
    "event_id": pl.String,
    "match_id": pl.Int64,
    "start_s": pl.Float64,
    "end_s": pl.Float64,
    "victim_id": pl.Int64,
    "attacker_ids": pl.List(pl.Int64),
    "attacker_first_s": pl.List(pl.Float64),
    "auto_label": pl.String,
    "code": pl.String,
    "reason": pl.String,
    "damage": pl.Float64,
    "damage_ratio": pl.Float64,
    "pressure_ratio": pl.Float64,
    "victim_died": pl.Boolean,
    "counter_kill": pl.Boolean,
    "victim_lane": pl.Int64,
}
ARRIVAL_CODES = {"cross_lane", "jungle"}


@dataclass(frozen=True)
class Hit:
    tick: int
    second: float
    attacker: int
    victim: int
    damage: float
    health: int | None


@dataclass
class PairSegment:
    hits: list[Hit] = field(default_factory=list)

    @property
    def first(self) -> Hit:
        return self.hits[0]

    @property
    def last(self) -> Hit:
        return self.hits[-1]

    @property
    def simultaneous(self) -> bool:
        return any(
            hit.attacker != self.first.attacker for hit in self.hits if hit.tick == self.first.tick
        )


@dataclass(frozen=True)
class Kill:
    tick: int
    victim: int
    killer: int | None
    assists: tuple[int, ...]
    second: float


class KillIndex:
    def __init__(self, frame: pl.DataFrame):
        columns = ("tick", "victim_hero_id", "attacker_hero_id", "assister_hero_ids", "match_s")
        self.deaths = defaultdict(list)
        self.ticks = defaultdict(list)
        for tick, victim, killer, assists, second in (
            frame.select(*columns).sort("tick").iter_rows()
        ):
            self.ticks[victim].append(tick)
            self.deaths[victim].append(Kill(tick, victim, killer, tuple(assists or ()), second))

    def died_between(self, hero: int, lo: int, hi: int) -> bool:
        ticks = self.ticks.get(hero, ())
        i = bisect_left(ticks, lo)
        return i < len(ticks) and ticks[i] < hi

    def next_death(self, hero: int, first_tick: int) -> Kill | None:
        ticks = self.ticks.get(hero, ())
        i = bisect_left(ticks, first_tick)
        return self.deaths[hero][i] if i < len(ticks) else None


def pair_segments(hits: pl.DataFrame, kills: KillIndex, rules: GankRules) -> list[PairSegment]:
    """Sort by unordered hero pair and tick, then preserve both directions per tick."""
    identity = ("attacker_hero_id", "victim_hero_id")
    contacts = (
        hits.filter(pl.col("damage") > 0)
        .group_by(*identity, "tick", "match_s")
        .agg(pl.col("damage").sum(), pl.col("victim_health_new").min())
        .with_columns(
            pl.min_horizontal(identity).alias("a"), pl.max_horizontal(identity).alias("b")
        )
        .sort("a", "b", "tick", "attacker_hero_id")
        .select("a", "b", "tick", "match_s", *identity, "damage", "victim_health_new")
    )
    result = []
    for (a, b), entries in groupby(contacts.iter_rows(), key=lambda row: row[:2]):
        segment = PairSegment()
        for tick, rows in groupby(entries, key=lambda row: row[2]):
            rows = list(rows)
            time = rows[0][3]
            # 同一对英雄的双向伤害归入同一交战段。长时间中断或任一方死亡后，下一次接触另起一段。
            if segment.hits and (
                time - segment.last.second > rules.pair_gap_s
                or kills.died_between(a, segment.last.tick, tick)
                or kills.died_between(b, segment.last.tick, tick)
            ):
                result.append(segment)
                segment = PairSegment()
            segment.hits.extend(Hit(*row[2:]) for row in rows)
        result.append(segment)
    return sorted(
        result,
        key=lambda segment: (segment.first.tick, segment.first.victim, segment.first.attacker),
    )


@dataclass(frozen=True)
class Opening:
    segment: PairSegment
    code: str
    victim_state: State | None
    victim_lane: int | None

    @property
    def hit(self) -> Hit:
        return self.segment.first


def _prior_state(
    hero: int,
    hit: Hit,
    lookback: float,
    context: ReplayContext,
    kills: KillIndex,
) -> State | None:
    sample = context.previous_state(hero, hit.second - lookback)
    if sample is not None and not kills.died_between(hero, sample[0], hit.tick):
        return sample[1]
    return None


def _crossed_lane(
    hit: Hit,
    offender: State,
    defender: State,
    target: LanePosition,
    context: ReplayContext,
    kills: KillIndex,
) -> bool:
    rules = context.rules
    lane = target.lane
    if dist(offender.xy, defender.xy) > rules.fight_radius:
        return False
    if context.lane_position(offender, hit.second).lane != lane:
        return False
    home = context.start_lanes.get(hit.attacker)
    for lookback in (rules.arrival_lookback_s, rules.arrival_history_s):
        prior_victim = _prior_state(hit.victim, hit, lookback, context, kills)
        prior_attacker = _prior_state(hit.attacker, hit, lookback, context, kills)
        if prior_victim is None or prior_attacker is None:
            continue
        second = hit.second - lookback
        prior_victim_lane = context.lane_position(prior_victim, second)
        prior_attacker_lane = context.lane_position(prior_attacker, second)
        changed_lane = (
            prior_attacker_lane.lane is not None and prior_attacker_lane.lane != lane
        ) or (prior_attacker_lane.jungle and home is not None and home != lane)
        if (
            prior_victim_lane.lane == lane
            and changed_lane
            and dist(prior_attacker.xy, prior_victim.xy) >= rules.arrival_distance
            and dist(prior_attacker.xy, defender.xy) >= rules.arrival_distance
            and dist(prior_attacker.xy, offender.xy) >= rules.arrival_distance
        ):
            return True
    return False


def _opening(segment: PairSegment, context: ReplayContext, kills: KillIndex) -> Opening:
    hit = segment.first
    tick = hit.tick - 1
    defender = context.state(hit.victim, tick, hit.second)
    offender = context.state(hit.attacker, tick, hit.second)
    target = context.lane_position(defender, hit.second)
    lookback = context.rules.arrival_lookback_s
    prior_victim = _prior_state(hit.victim, hit, lookback, context, kills)
    prior_attacker = _prior_state(hit.attacker, hit, lookback, context, kills)
    code = "missing_context"
    if segment.simultaneous:
        code = "simultaneous"
    elif defender and offender:
        prior_victim_lane = context.lane_position(prior_victim, hit.second - lookback)
        prior_attacker_lane = context.lane_position(prior_attacker, hit.second - lookback)
        attacker_home = context.start_lanes.get(hit.attacker)
        victim_home = context.start_lanes.get(hit.victim)
        prior_apart = (
            prior_attacker is not None
            and prior_victim is not None
            and dist(prior_attacker.xy, prior_victim.xy) >= context.rules.arrival_distance
        )
        if target.lane is not None:
            lane = target.lane
            current_attacker = context.lane_position(offender, hit.second)
            guardians_alive = all(
                context.guardian_status(context.teams[hero], lane, hit.second)
                for hero in (hit.attacker, hit.victim)
            )
            if _crossed_lane(hit, offender, defender, target, context, kills):
                code = "cross_lane"
            elif guardians_alive and (
                (attacker_home == victim_home == lane)
                or (
                    current_attacker.lane == prior_attacker_lane.lane == lane
                    and prior_victim_lane.lane == lane
                )
            ):
                code = "same_lane"
            elif prior_attacker_lane.lane == lane and not prior_apart:
                code = "local_lane"
            else:
                code = "lane_ambiguous"
        elif target.jungle:
            code = "jungle_ambiguous"
            if prior_apart and dist(offender.xy, defender.xy) <= context.rules.fight_radius:
                code = "jungle"
        else:
            code = "lane_ambiguous"
    return Opening(segment, code, defender, target.lane)


def _group_openings(
    openings: list[Opening],
    kills: KillIndex,
    rules: GankRules,
) -> list[list[Opening]]:
    """Merge nearby openings on one target without turning the local duel into an ambush."""
    candidates = defaultdict(list)
    groups = []
    for opening in openings:
        hit = opening.hit
        if opening.code not in ARRIVAL_CODES:
            groups.append([opening])
            continue
        previous = candidates[hit.victim]
        if previous:
            first = previous[0]
            latest = previous[-1]
            nearby = (
                latest.victim_state is not None
                and opening.victim_state is not None
                and dist(latest.victim_state.xy, opening.victim_state.xy) <= rules.fight_radius
            )
            overlapping = hit.tick <= max(item.segment.last.tick for item in previous)
            preceding_death = kills.next_death(hit.victim, first.hit.tick)
            shared_death = (
                preceding_death is not None
                and hit.tick <= preceding_death.tick
                and any(
                    preceding_death.second <= item.segment.last.second + rules.death_grace_s
                    and (
                        item.hit.attacker == preceding_death.killer
                        or item.hit.attacker in preceding_death.assists
                    )
                    for item in previous
                )
            )
            if not kills.died_between(hit.victim, first.hit.tick, hit.tick) and (
                overlapping
                or shared_death
                or (hit.second - latest.hit.second <= rules.join_s and nearby)
            ):
                previous.append(opening)
                continue
        candidates[hit.victim] = [opening]
        groups.append(candidates[hit.victim])
    return groups


class NearbyCombat:
    def __init__(self, segments: list[PairSegment], context: ReplayContext):
        self.context = context
        self.seconds = defaultdict(list)
        for segment in segments:
            for hit in segment.hits:
                self.seconds[floor(hit.second)].append(hit)

    def team_fight(self, first: Hit, position: Point) -> bool:
        rules = self.context.rules
        start = first.second - rules.fight_window_s
        end = first.second + rules.fight_window_s
        damage = defaultdict(float)
        for second in range(floor(start), floor(end) + 1):
            for hit in self.seconds.get(second, ()):
                if start <= hit.second <= end:
                    damage[hit.attacker, hit.victim] += hit.damage
        involved = defaultdict(set)
        states = {}
        for attacker, victim in damage:
            for hero in (attacker, victim):
                if hero not in states:
                    states[hero] = self.context.state(hero, first.tick - 1, first.second)
            a, v = states[attacker], states[victim]
            if (
                a
                and v
                and damage[attacker, victim] >= v.max_health * rules.fight_contact_ratio
                and dist(position, a.xy) <= rules.fight_radius
                and dist(position, v.xy) <= rules.fight_radius
            ):
                involved[self.context.teams[attacker]].add(attacker)
                involved[self.context.teams[victim]].add(victim)
        sizes = sorted(len(heroes) for heroes in involved.values())
        return len(sizes) == 2 and sizes[0] >= 3


def _label_group(
    openings: list[Opening],
    kills: KillIndex,
    combat: NearbyCombat,
    *,
    allow_counter_kill_only: bool = True,
):
    rules = combat.context.rules
    first = openings[0]
    victim = first.hit.victim
    people = {opening.hit.attacker for opening in openings}
    state = first.victim_state
    end_s = max(opening.segment.last.second for opening in openings)
    death = kills.next_death(victim, first.hit.tick)
    credited = death is not None and (
        death.killer in people or not people.isdisjoint(death.assists)
    )
    victim_died = death is not None and (
        death.second <= end_s or (credited and death.second <= end_s + rules.death_grace_s)
    )
    credited = victim_died and credited
    if victim_died:
        end_s = max(end_s, death.second)
    counter_kill = False
    damage = 0.0
    first_hit_s = {}
    pressure = defaultdict(float)
    min_health = None
    for opening in openings:
        attacker = opening.hit.attacker
        first_hit_s.setdefault(attacker, opening.hit.second)
        incoming = [hit for hit in opening.segment.hits if hit.victim == victim]
        # 按每名进攻者自己的首击开始计算短期伤害，避免后续拉锯战放大最初威胁。
        burst = [
            hit for hit in incoming if hit.second <= first_hit_s[attacker] + rules.threat_window_s
        ]
        damage += sum(hit.damage for hit in incoming)
        pressure[attacker] += sum(hit.damage for hit in burst)
        health = [hit.health for hit in burst if hit.health is not None]
        if health:
            min_health = min(health) if min_health is None else min(min_health, *health)
        lost_attacker = kills.next_death(attacker, opening.hit.tick)
        if (
            lost_attacker
            and lost_attacker.killer == victim
            and lost_attacker.second <= opening.segment.last.second + rules.death_grace_s
        ):
            counter_kill = True
            end_s = max(end_s, lost_attacker.second)
    damage_ratio = min(1.0, damage / state.max_health) if state else None
    pressure_ratio = min(1.0, sum(pressure.values()) / state.max_health) if state else None
    contributors = sum(
        state is not None and amount >= state.max_health * rules.contributor_ratio
        for amount in pressure.values()
    )
    # 高伤害可直接确认威胁。多人有效参与、目标濒危或击杀归因明确时，可降低所需伤害比例。
    threat = pressure_ratio is not None and (
        pressure_ratio >= rules.threat_ratio
        or (contributors >= 2 and pressure_ratio >= rules.group_threat_ratio)
        or (
            pressure_ratio >= rules.poke_ratio
            and (
                credited
                or (
                    min_health is not None
                    and min_health <= state.max_health * rules.danger_health_ratio
                )
            )
        )
    )
    # V1 accepted a counter-kill as corroboration of otherwise weak damage.
    # V2 keeps the outcome for review without inferring danger from it alone.
    counter_only = (
        counter_kill
        and not threat
        and pressure_ratio is not None
        and pressure_ratio >= rules.poke_ratio
    )

    origins = {opening.code for opening in openings}
    if first.code == "simultaneous":
        label, code, reason = (
            "uncertain",
            "simultaneous",
            "双方在同一 tick 首次造成伤害，无法确定先手",
        )
    elif first.code == "same_lane":
        label, code, reason = "non_gank", "same_lane", "一塔仍在时的本线对抗，按交战起点判断"
    elif state and combat.team_fight(first.hit, state.xy):
        label, code, reason = "non_gank", "team_fight", "同一地点附近同时出现双方各至少三人的交战"
    elif not state or "missing_context" in origins:
        label, code, reason = (
            "uncertain",
            "missing_context",
            "缺少足够的首击位置、兵线或历史状态证据",
        )
    elif counter_only and not allow_counter_kill_only and origins <= ARRIVAL_CODES:
        label, code, reason = (
            "uncertain",
            "counter_only",
            "目标反杀进攻者，但伤害、濒危和击杀归因均不足以独立确认威胁",
        )
    elif (threat or counter_only) and origins <= ARRIVAL_CODES:
        label, code = "gank", first.code
        origin = "跨线抵达后先手" if code == "cross_lane" else "双方此前分离，在野区重新先手"
        evidence = (
            "目标死亡且有进攻方击杀或助攻"
            if credited
            else "目标存活或反击，首击后的伤害显示明确威胁"
        )
        reason = f"{origin}；{evidence}"
    elif (
        not victim_died
        and not counter_kill
        and pressure_ratio < rules.poke_ratio
        and damage_ratio < rules.poke_ratio
        and min_health is not None
        and min_health > state.max_health * rules.danger_health_ratio
        and origins <= {"local_lane", "lane_ambiguous"}
    ):
        label, code, reason = "non_gank", "poke", "兵线附近的短时低伤害消耗，目标无明显危险"
    elif origins <= ARRIVAL_CODES:
        label, code, reason = (
            "uncertain",
            "limited_threat",
            "存在跨线或野区先手，但伤害不足以确认威胁",
        )
    else:
        label, code, reason = (
            "uncertain",
            "ambiguous_origin",
            "难以区分本地交战、追击或新加入的进攻者",
        )
    return (
        label,
        code,
        reason,
        damage,
        damage_ratio,
        pressure_ratio,
        victim_died,
        counter_kill,
        end_s,
    )
