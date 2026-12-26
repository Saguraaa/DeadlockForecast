"""Replay-based Gank attribution using the engagement before each opening."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import dist, floor

import polars as pl

from .gank import (
    EVENT_SCHEMA,
    Hit,
    KillIndex,
    NearbyCombat,
    Opening,
    _group_openings,
    _label_group,
    _opening,
    _prior_state,
    pair_segments,
)
from .gank_context import GankRules, ReplayContext, State

EVIDENCE_SCHEMA = pl.Struct(
    {
        "hero_id": pl.Int64,
        "first_s": pl.Float64,
        "decision": pl.String,
        "distance_first": pl.Float64,
        "distance_8s": pl.Float64,
        "attacker_closure": pl.Float64,
        "victim_closure": pl.Float64,
        "near_samples": pl.Int64,
        "pair_last_contact_s": pl.Float64,
        "attacker_active": pl.Boolean,
        "victim_active": pl.Boolean,
        "attacker_side_active": pl.Int64,
        "victim_side_active": pl.Int64,
        "pressure_ratio": pl.Float64,
        "historical_attacker_side": pl.Int64,
        "historical_victim_side": pl.Int64,
        "historical_live_edges": pl.Int64,
        "historical_span_s": pl.Float64,
        "attacker_recent_local": pl.Boolean,
        "victim_started_local": pl.Boolean,
        "origin": pl.String,
        "nearby_attacker_side": pl.Int64,
        "nearby_victim_side": pl.Int64,
        "separated_samples": pl.Int64,
        "local_fight_role": pl.String,
    }
)
EVENT_SCHEMA_V2 = {**EVENT_SCHEMA, "opening_evidence": pl.List(EVIDENCE_SCHEMA)}
HISTORY_S = 15
MOVEMENT_S = 8
ACTIVE_S = 8
LOCAL_HISTORY_S = 11
LIVE_EDGE_S = 3.0
CONTRIBUTION_S = 6.0
PAIR_HISTORY_S = 30
ARRIVAL_GRACE_S = 1.0


@dataclass(frozen=True)
class Movement:
    current: float | None = None
    prior: float | None = None
    attacker: float | None = None
    victim: float | None = None
    near: int = 0
    separated: int = 0


def _movement(hit: Hit, context: ReplayContext, kills: KillIndex) -> Movement:
    attacker = context.state(hit.attacker, hit.tick - 1, hit.second)
    victim = context.state(hit.victim, hit.tick - 1, hit.second)
    if attacker is None or victim is None:
        return Movement()
    current = dist(attacker.xy, victim.xy)
    samples = {}
    for offset in range(1, MOVEMENT_S + 1):
        a = _prior_state(hit.attacker, hit, offset, context, kills)
        v = _prior_state(hit.victim, hit, offset, context, kills)
        if a and v:
            samples[offset] = a.xy, v.xy
    near = sum(
        offset in samples and dist(*samples[offset]) <= context.rules.fight_radius
        for offset in (1, 2, 3)
    )
    if not samples:
        return Movement(current=current)
    a, v = samples[max(samples)]
    a_fixed = dist(attacker.xy, v)
    v_fixed = dist(a, victim.xy)
    prior = dist(a, v)
    # 分别将受击者固定在起点和终点，取两种情况下攻击者造成的距离缩短量的平均值。
    # 这样可以区分主动接近目标与目标自己走近攻击者。
    attacker_closure = (prior - a_fixed + v_fixed - current) / 2
    victim_closure = prior - current - attacker_closure
    separated = sum(
        offset >= 4 and dist(*sample) >= max(context.rules.arrival_distance, current + 650)
        for offset, sample in samples.items()
    )
    return Movement(
        current,
        dist(*samples[8]) if 8 in samples else None,
        attacker_closure,
        victim_closure,
        near,
        separated,
    )


@dataclass(frozen=True)
class Engagement:
    pair_last: float | None
    active: frozenset[int]
    attacker_recent: bool = False
    victim_started: bool = False
    nearby_attackers: int = 0
    nearby_victims: int = 0
    historical_attackers: int = 0
    historical_victims: int = 0
    historical_live_edges: int = 0
    historical_span: float | None = None
    historical_involved: frozenset[int] = frozenset()
    local_fight_role: str | None = None


def _fight_role(
    hit: Hit,
    center: State,
    contacts: list[tuple[Hit, float, bool]],
    context: ReplayContext,
    kills: KillIndex,
) -> str | None:
    """Distinguish fighting a teammate before the switch from arriving in the same wave."""
    rules = context.rules
    pressure = defaultdict(float)
    shots = {}
    first_contact = {}
    team_kills = {}
    for contact, ratio, enemy_at_site in contacts:
        enemy, ally = contact.attacker, contact.victim
        if context.teams[enemy] != context.teams[hit.attacker]:
            enemy, ally = ally, enemy
        if kills.died_between(enemy, contact.tick, hit.tick):
            continue
        if ally == hit.victim:
            if contact.attacker == ally and not kills.died_between(ally, contact.tick, hit.tick):
                shots[enemy] = max(shots.get(enemy, -1), contact.tick)
            continue
        age = hit.second - contact.second
        if enemy_at_site and age >= ARRIVAL_GRACE_S:
            first_contact[enemy] = min(first_contact.get(enemy, hit.tick), contact.tick)
        death = kills.next_death(ally, contact.tick)
        if death and death.tick < hit.tick:
            if contact.tick == death.tick:
                team_kills[ally, death.tick] = death
        elif enemy_at_site and ARRIVAL_GRACE_S <= age <= ACTIVE_S:
            pressure[enemy] += ratio

    established = {enemy for enemy, ratio in pressure.items() if ratio >= rules.fight_contact_ratio}
    for death in team_kills.values():
        # An ended solo duel is not a continuing team fight.
        credited = {death.killer, *death.assists} & set(context.teams)
        if len(credited) < 2 or hit.attacker not in credited:
            continue
        rejoined = any(shots.get(enemy, -1) > death.tick for enemy in credited)
        if hit.second - death.second > ACTIVE_S and not rejoined:
            continue
        # Assists can come from a different fight. Require local contact and
        # presence at the kill in this life.
        if hit.attacker not in first_contact:
            continue
        if first_contact[hit.attacker] > death.tick and not rejoined:
            continue
        if kills.died_between(hit.attacker, death.tick, hit.tick):
            continue
        actor = context.state(hit.attacker, death.tick - 1, death.second)
        ally = context.state(death.victim, death.tick - 1, death.second)
        if actor and ally and dist(actor.xy, ally.xy) <= 1.25 * rules.fight_radius:
            established.add(hit.attacker)
    if hit.attacker in established:
        return "existing"
    if not established or hit.attacker in first_contact:
        return None
    # Require an approach to the battle site itself. A runner moving toward
    # a stationary opponent cannot make that opponent a fresh reinforcement.
    prior = _prior_state(hit.attacker, hit, 4, context, kills)
    if prior and dist(prior.xy, center.xy) > 1.25 * rules.fight_radius:
        return "arrival"
    return None


def _engagement(hit: Hit, combat: NearbyCombat, kills: KillIndex) -> Engagement:
    context = combat.context
    states = {hero: context.state(hero, hit.tick - 1, hit.second) for hero in context.teams}
    center = states[hit.victim]
    if center is None:
        return Engagement(None, frozenset())
    local = {
        hero
        for hero, state in states.items()
        if state and dist(state.xy, center.xy) <= 1.25 * context.rules.fight_radius
    }
    pair_last = None
    damage = defaultdict(float)
    attacker_recent = victim_started = False
    victim_outgoing = defaultdict(float)
    history = defaultdict(list)
    site_contacts = []
    for second in range(floor(hit.second - PAIR_HISTORY_S), floor(hit.second) + 1):
        for contact in combat.seconds.get(second, ()):
            age = hit.second - contact.second
            if contact.tick >= hit.tick or age > PAIR_HISTORY_S:
                continue
            pair = {contact.attacker, contact.victim}
            if age > HISTORY_S and pair != {hit.attacker, hit.victim}:
                continue
            participants_alive = not any(
                kills.died_between(hero, contact.tick, hit.tick) for hero in pair
            )
            if pair == {hit.attacker, hit.victim} and participants_alive:
                pair_last = contact.second if pair_last is None else max(pair_last, contact.second)
            if age > LOCAL_HISTORY_S:
                continue
            source = context.state(contact.attacker, contact.tick - 1, contact.second)
            other = context.state(contact.victim, contact.tick - 1, contact.second)
            target_then = context.state(hit.victim, contact.tick - 1, contact.second)
            radius = 1.25 * context.rules.fight_radius
            if (
                source
                and other
                and dist(source.xy, other.xy) <= 1.4 * context.rules.fight_radius
                and max(dist(source.xy, center.xy), dist(other.xy, center.xy)) <= 1.6 * radius
            ):
                # Only the enemy needs to be inside the switch radius. The ally
                # firing at them may be further away or already retreating.
                source_is_enemy = context.teams[contact.attacker] == context.teams[hit.attacker]
                enemy = source if source_is_enemy else other
                site_contacts.append(
                    (
                        contact,
                        contact.damage / other.max_health,
                        dist(enemy.xy, center.xy) <= radius,
                    )
                )
            if (
                source
                and other
                and (
                    max(dist(source.xy, center.xy), dist(other.xy, center.xy)) <= radius
                    or (
                        target_then
                        and dist(target_then.xy, center.xy) <= 1.6 * radius
                        and max(dist(source.xy, target_then.xy), dist(other.xy, target_then.xy))
                        <= radius
                    )
                )
            ):
                history[contact.attacker, contact.victim].append(
                    (contact.second, contact.damage / other.max_health, participants_alive)
                )
            if age > ACTIVE_S:
                continue
            if hit.attacker in pair or contact.attacker == hit.victim:
                at_site = (
                    source is not None
                    and other is not None
                    and dist(source.xy, center.xy) <= 1.4 * context.rules.fight_radius
                    and dist(other.xy, center.xy) <= 1.4 * context.rules.fight_radius
                    and contact.damage >= other.max_health * context.rules.fight_contact_ratio
                )
                attacker_recent |= at_site and hit.attacker in pair
                victim_started |= at_site and contact.attacker == hit.victim
            if contact.attacker == hit.victim and contact.victim in local:
                victim_outgoing[contact.victim] += contact.damage
            if not participants_alive or not pair <= local:
                continue
            damage[contact.attacker, contact.victim] += contact.damage
    active = frozenset(
        hero
        for (attacker, victim), amount in damage.items()
        if amount >= states[victim].max_health * context.rules.fight_contact_ratio
        for hero in (attacker, victim)
    )
    victim_started |= any(
        damage >= states[enemy].max_health * context.rules.fight_contact_ratio
        for enemy, damage in victim_outgoing.items()
    )
    qualified = {
        edge: entries
        for edge, entries in history.items()
        if sum(ratio for _, ratio, _ in entries) >= context.rules.fight_contact_ratio
    }
    anchor = hit.victim if any(hit.victim in edge for edge in qualified) else hit.attacker
    involved = {anchor} if any(anchor in edge for edge in qualified) else set()
    for _ in range(len(context.teams)):
        joined = involved | {
            hero for edge in qualified if involved.intersection(edge) for hero in edge
        }
        if joined == involved:
            break
        involved = joined
    local_history = {edge: entries for edge, entries in qualified.items() if set(edge) <= involved}
    times = [second for entries in local_history.values() for second, _, _ in entries]
    live_edges = {
        tuple(sorted(edge))
        for edge, entries in local_history.items()
        if sum(
            ratio
            for second, ratio, alive in entries
            if alive and hit.second - second <= LIVE_EDGE_S
        )
        >= context.rules.fight_contact_ratio * 0.6
    }
    historical_attackers = sum(
        context.teams[hero] == context.teams[hit.attacker] for hero in involved
    )
    nearby_attackers = sum(context.teams[hero] == context.teams[hit.attacker] for hero in local)
    return Engagement(
        pair_last,
        active,
        attacker_recent,
        victim_started,
        nearby_attackers,
        len(local) - nearby_attackers,
        historical_attackers,
        len(involved) - historical_attackers,
        len(live_edges),
        max(times) - min(times) if times else None,
        frozenset(involved),
        _fight_role(hit, center, site_contacts, context, kills),
    )


def _prior_fight_decision(
    opening: Opening,
    engagement: Engagement,
    movement: Movement,
    entered: bool,
    ally_count: int,
    enemy_count: int,
) -> str | None:
    """Classify the previous fight before scoring this attacker's damage."""
    hit = opening.hit
    a_active = hit.attacker in engagement.active
    v_active = hit.victim in engagement.active
    if a_active and (
        (v_active and ((movement.attacker or 0) < 800 or min(ally_count, enemy_count) >= 2))
        or ((movement.attacker or 0) < 1600 and ally_count >= 2)
    ):
        return "target_switch"
    if (
        (a_active and (engagement.victim_started or (movement.victim or 0) >= 1000))
        or min(ally_count, enemy_count) >= 3
        or (not entered and v_active and ally_count >= 3)
        or (engagement.victim_started and max(movement.attacker or 0, movement.victim or 0) < 700)
        or (v_active and enemy_count >= 3 and engagement.pair_last is not None)
    ):
        return "active_team_fight"
    if (
        engagement.local_fight_role == "existing"
        and movement.current is not None
        and ((movement.victim or 0) >= 1000 or (not entered and movement.near >= 2))
    ):
        return "target_switch"
    if engagement.attacker_recent and (v_active or engagement.victim_started):
        return (
            "target_switch"
            if max(movement.attacker or 0, movement.victim or 0) < 1600
            else "ambiguous_engagement"
        )
    if (
        min(engagement.historical_attackers, engagement.historical_victims) >= 2
        and engagement.historical_attackers + engagement.historical_victims >= 5
        and (engagement.historical_span or 0) >= 2
        and engagement.historical_live_edges >= 2
        and hit.victim in engagement.historical_involved
        and (
            hit.attacker in engagement.historical_involved
            or min(engagement.historical_attackers, engagement.historical_victims) >= 3
        )
    ):
        return "active_team_fight"
    if (
        engagement.victim_started
        and (movement.victim or 0) > 750
        and ((movement.attacker or 0) < 800 or a_active)
    ) or (
        opening.victim_state is not None
        and a_active
        and opening.code not in _ARRIVAL
        and (movement.attacker or 0) < 2100
    ):
        return "ambiguous_engagement"
    return None


def _assess(opening: Opening, combat: NearbyCombat, kills: KillIndex) -> dict:
    hit = opening.hit
    context = combat.context
    rules = context.rules
    movement = _movement(hit, context, kills)
    engagement = _engagement(hit, combat, kills)
    active = engagement.active
    a_active = hit.attacker in active
    v_active = hit.victim in active
    ally_count = sum(context.teams[h] == context.teams[hit.attacker] for h in active)
    enemy_count = len(active) - ally_count
    state = opening.victim_state
    # 以首轮伤害占受击者最大生命值的比例衡量威胁。这些事后证据只用于离线标注。
    incoming = [
        item
        for item in opening.segment.hits
        if item.attacker == hit.attacker
        and item.second <= hit.second + min(CONTRIBUTION_S, rules.threat_window_s)
    ]
    pressure = sum(item.damage for item in incoming) / state.max_health if state else None
    last_death = any(
        hit.second - 3 <= death.second and death.tick < hit.tick
        for death in kills.deaths.get(hit.attacker, ())
    )
    entered = (
        movement.current is not None
        and movement.current <= rules.fight_radius
        and movement.separated >= 2
    )
    # 攻击者即使进入已有团战，也可能形成新增威胁。确认其刚赶到且此前未与目标交火后，
    # 跳过原战场转火的判别，仍需检查先手与伤害证据。
    reinforcement = (
        engagement.local_fight_role == "arrival"
        and entered
        and (movement.attacker or 0) >= rules.fight_radius
        and engagement.pair_last is None
    )
    fight_decision = (
        None
        if reinforcement
        else _prior_fight_decision(opening, engagement, movement, entered, ally_count, enemy_count)
    )
    same_home = context.start_lanes.get(hit.attacker) is not None and context.start_lanes[
        hit.attacker
    ] == context.start_lanes.get(hit.victim)
    origin = opening.code if opening.code in _ARRIVAL else "local_ambush"
    victim_lane = context.lane_position(state, hit.second)
    if victim_lane.jungle:
        origin = "jungle"
    if last_death:
        decision = "posthumous"
    elif opening.code == "simultaneous":
        decision = "simultaneous"
    elif opening.code == "same_lane":
        decision = "same_lane"
    elif engagement.pair_last is not None and (
        (same_home and hit.second - engagement.pair_last <= PAIR_HISTORY_S)
        or (
            hit.second - engagement.pair_last <= HISTORY_S
            and (not entered or (movement.attacker or 0) < 1000)
        )
    ):
        decision = "continued_contact"
    elif fight_decision is not None:
        decision = fight_decision
    elif engagement.pair_last is not None and (
        hit.second - engagement.pair_last <= HISTORY_S or (movement.attacker or 0) < 1300
    ):
        decision = "possible_pursuit"
    elif movement.current is None:
        decision = "missing_context"
    elif pressure is not None and pressure < rules.contributor_ratio:
        decision = (
            "limited_threat"
            if entered
            and (
                len(incoming) > 1
                or (movement.near >= 2 and (movement.attacker or 0) >= 450 and ally_count <= 1)
                or hit.health is None
                or hit.health <= state.max_health * rules.danger_health_ratio
            )
            else "minor_contribution"
        )
    elif (
        entered
        and (movement.near or len(incoming) >= 2 or hit.health == 0)
        and (
            (movement.attacker or 0) >= (1800 if origin == "local_ambush" else 800)
            or ((movement.victim or 0) >= 1400 and not v_active)
        )
    ):
        crowded = min(engagement.nearby_attackers, engagement.nearby_victims) >= 3
        forced_entry = (
            origin == "local_ambush"
            and engagement.nearby_victims >= 4
            and (engagement.victim_started or v_active)
        )
        already_fighting = (
            crowded
            and min(ally_count, enemy_count) >= 1
            and state
            and combat.team_fight(hit, state.xy)
        )
        weak_local = (
            origin == "local_ambush"
            and (movement.victim or 0) < 1400
            and (movement.prior or 0) < 2600
        )
        decision = (
            "ambiguous_engagement"
            if not reinforcement and (already_fighting or forced_entry)
            else origin
        )
        if weak_local:
            decision = "ambiguous_origin"
    else:
        decision = "ambiguous_origin"
    return {
        "hero_id": hit.attacker,
        "first_s": hit.second,
        "decision": decision,
        "distance_first": movement.current,
        "distance_8s": movement.prior,
        "attacker_closure": movement.attacker,
        "victim_closure": movement.victim,
        "near_samples": movement.near,
        "pair_last_contact_s": engagement.pair_last,
        "attacker_active": a_active,
        "victim_active": v_active,
        "attacker_side_active": ally_count,
        "victim_side_active": enemy_count,
        "pressure_ratio": pressure,
        "historical_attacker_side": engagement.historical_attackers,
        "historical_victim_side": engagement.historical_victims,
        "historical_live_edges": engagement.historical_live_edges,
        "historical_span_s": engagement.historical_span,
        "attacker_recent_local": engagement.attacker_recent,
        "victim_started_local": engagement.victim_started,
        "origin": origin,
        "nearby_attacker_side": engagement.nearby_attackers,
        "nearby_victim_side": engagement.nearby_victims,
        "separated_samples": movement.separated,
        "local_fight_role": engagement.local_fight_role,
    }


_ARRIVAL = {"cross_lane", "jungle"}
_NEGATIVE = {
    "posthumous": "进攻者在首击前已阵亡",
    "same_lane": "本线对抗",
    "continued_contact": "双方此前已有交火，当前仍属原接触",
    "target_switch": "原交战参与者在同一战场转火",
    "active_team_fight": "首击落在此前已进行的多人团战",
    "minor_contribution": "该进攻者的首轮伤害低于独立贡献门槛",
}


class _ThreatContext:
    """Reuse the shared outcome calculation after classifying prior combat."""

    def __init__(self, context: ReplayContext):
        self.context = context

    def team_fight(self, first, position):
        return False


def _concurrent_groups(groups: list[list[Opening]], join_s: float):
    """A much later opening cannot support the first group's initial threat."""
    for group in groups:
        current = []
        for opening in group:
            if current and opening.hit.second - current[0].hit.second > join_s:
                yield current
                current = []
            current.append(opening)
        if current:
            yield current


def label_match_v2(
    match_id: int,
    hits: pl.DataFrame,
    kills: pl.DataFrame,
    states: pl.DataFrame,
    roster: pl.DataFrame,
    waves: pl.DataFrame,
    buildings: pl.DataFrame,
    rules: GankRules | None = None,
) -> pl.DataFrame:
    rules = rules or GankRules()
    context = ReplayContext(roster, states, waves, buildings, rules)
    kill_index = KillIndex(kills)
    segments = pair_segments(hits, kill_index, rules)
    combat = NearbyCombat(segments, context)
    threat_context = _ThreatContext(context)
    evidence = {}
    openings = []
    # 先逐个判断进攻者的来向与交战历史，再按受击者合并同期威胁，避免把原对手一并算作增援。
    for segment in segments:
        opening = _opening(segment, context, kill_index)
        hit = opening.hit
        assessment = _assess(opening, combat, kill_index)
        evidence[hit.victim, hit.attacker, hit.tick] = assessment
        decision = assessment["decision"]
        openings.append(replace(opening, code="jungle" if decision == "local_ambush" else decision))
    rows = []
    positive_ends = {}
    positive_deaths = set()
    groups = _group_openings(openings, kill_index, rules)
    for group in sorted(_concurrent_groups(groups, rules.join_s), key=lambda g: g[0].hit.tick):
        first = group[0]
        hit = first.hit
        label, code, reason, damage, ratio, pressure, died, counter, end_s = _label_group(
            group, kill_index, threat_context, allow_counter_kill_only=False
        )
        if first.code in _NEGATIVE:
            label, code, reason = "non_gank", first.code, _NEGATIVE[first.code]
        elif first.code == "possible_pursuit":
            label, code, reason = "uncertain", first.code, "分离前已有接触，可能仍属同一次追击"
        elif first.code == "ambiguous_engagement":
            label, code, reason = (
                "uncertain",
                first.code,
                "首击前已有局部交火，无法确认是否加入原战",
            )
        elif label == "gank":
            code = evidence[hit.victim, hit.attacker, hit.tick]["decision"]
            reason = "近期有持续分离和重新接近，首轮伤害显示可独立归因的新威胁"
        death = kill_index.next_death(hit.victim, hit.tick) if died else None
        death_key = (hit.victim, death.tick) if death else None
        # 同一受击者的重叠事件或同一次死亡只归入最早正例，后续冲突记录保留为不确定。
        if label == "gank":
            if hit.second <= positive_ends.get(hit.victim, -float("inf")) or (
                death_key in positive_deaths
            ):
                label, code, reason = "uncertain", "overlapping_gank", "与同一受害者的更早正例重叠"
            else:
                positive_ends[hit.victim] = end_s
                if death_key:
                    positive_deaths.add(death_key)
        attackers = {}
        for opening in group:
            attackers.setdefault(opening.hit.attacker, opening.hit)
        keys = ",".join(f"{item.attacker}@{item.tick}" for item in attackers.values())
        rows.append(
            (
                f"{match_id}:{hit.victim}:{keys}",
                match_id,
                hit.second,
                end_s,
                hit.victim,
                list(attackers),
                [item.second for item in attackers.values()],
                label,
                code,
                reason,
                damage,
                ratio,
                pressure,
                died,
                counter,
                first.victim_lane,
                [evidence[item.victim, item.attacker, item.tick] for item in attackers.values()],
            )
        )
    return pl.DataFrame(rows, schema=EVENT_SCHEMA_V2, orient="row").sort("start_s", "event_id")
