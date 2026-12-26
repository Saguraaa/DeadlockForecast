"""Whole-second eligibility, event attribution and ordinary-death checks."""

from collections import defaultdict
from math import ceil

import numpy as np
import polars as pl

from .gank import KillIndex, pair_segments
from .gank_context import GankRules
from .gank_v2 import label_match_v2
from .protocol import SCORE_KEYS

KEY = ["match_id", "hero_id", "decision_s"]
HISTORY_FRAMES = 60
MAX_LEAD_S = 30
FPS = 2
DEATH_SCHEMA = {
    "match_id": pl.Int32,
    "hero_id": pl.Int32,
    "decision_s": pl.Int64,
    "frame_index": pl.Int64,
    "stage": pl.Int64,
    "in_combat": pl.Boolean,
    "death_tick": pl.Int64,
    "death_s": pl.Float64,
    "killer": pl.Int64,
    "reason": pl.String,
    "eligible": pl.Boolean,
}


def phase_change(buildings):
    if buildings.height != 12 or buildings.n_unique(["team_num", "lane", "kind"]) != 12:
        raise ValueError("Expected one guardian and one walker in each lane per team")
    lanes = {}
    walkers = {2: [], 3: []}
    for team, lane, kind, t in buildings.select(
        "team_num", "lane", "kind", "destroyed_s"
    ).iter_rows():
        if t is not None and not np.isfinite(t):
            raise ValueError("Invalid destruction timestamp")
        if kind == "guardian" and t is not None:
            lanes[lane] = min(lanes.get(lane, np.inf), t + 1)
        if kind == "walker":
            walkers[team].append(t if t is not None else np.inf)
    if any(len(x) != 3 for x in walkers.values()):
        raise ValueError("Expected three walkers per team")
    # 两条不同路线都已有守卫被毁后进入中期，守卫变化延迟一秒生效。任一队失去全部四足后进入后期。
    return (sorted(lanes.values()) + [np.inf, np.inf])[1], min(max(x) for x in walkers.values())


def invalid_frames(states, end):
    """Half-second prefix sums for missing/dead states and contiguous 120 s freezes."""
    t = states["match_s"].to_numpy() * 2
    if not len(t) or not np.isfinite(t).all() or t.min() < 0 or (np.diff(t) <= 0).any():
        raise ValueError("Expected a strictly increasing nonnegative state clock")
    ticks = np.rint(t).astype(int)
    if not np.allclose(ticks, t, atol=1e-6, rtol=0):
        raise ValueError("States must lie on a half-second clock")
    a = np.full((max(end, ticks[-1] + 1), 3), np.nan)
    a[ticks] = states.select("x", "y", "health").to_numpy()
    valid = np.zeros(len(a), bool)
    valid[ticks] = states["is_alive"].fill_null(False).to_numpy()
    valid &= np.isfinite(a).all(axis=1) & (a[:, 2] > 0)
    # 存活时坐标和血量连续 120 秒完全不变视为异常片段，避免把停滞状态当成普通负例。
    still = valid[1:] & valid[:-1] & (a[1:] == a[:-1]).all(axis=1)
    changes = np.flatnonzero(np.diff(np.r_[False, still, False]))
    freeze = np.zeros(len(a), bool)
    for i, j in changes.reshape(-1, 2):
        if j - i >= 240:
            freeze[i : j + 1] = True
    return np.r_[0, np.cumsum(~valid)], np.r_[0, np.cumsum(freeze)]


def evidence(hits, kills, events):
    # Index the opening of each *bidirectional* segment, including a victim's own first shot.
    codes = {}
    blocked = defaultdict(list)
    for e in events.iter_rows(named=True):
        if e["auto_label"] != "non_gank":
            blocked[e["victim_id"]].append((e["start_s"], e["end_s"]))
        for item in e["opening_evidence"]:
            key = (e["victim_id"], item["hero_id"], item["first_s"])
            codes[key] = (
                e["auto_label"],
                item["decision"],
                bool(item["attacker_active"] and item["victim_active"]),
            )
    history = defaultdict(list)
    for seg in pair_segments(hits, kills, GankRules()):
        first = seg.first
        proof = codes.get(
            (first.victim, first.attacker, first.second), ("unknown", "unknown", False)
        )
        for hit in seg.hits:
            for hero, other in [(hit.victim, hit.attacker), (hit.attacker, hit.victim)]:
                history[hero].append(
                    (hit.second, hit.tick, other, hero == hit.victim, first.second, proof)
                )
    return blocked, history


def same_fight(hero, t, history, deaths):
    """Build the hero's pre-decision combat component, without later exchanges."""
    reached = {hero}
    queue = [hero]
    while queue:
        source = queue.pop()
        for at, tick, other, *_ in history.get(source, ()):
            if other in reached or not t - 8 <= at < t:
                continue
            if any(
                tick <= d.tick and d.second <= t for u in (source, other) for d in deaths.get(u, ())
            ):
                continue
            reached.add(other)
            queue.append(other)
    return reached


def source_check(t, death, contacts, teams, lanes, deaths, history):
    """Check every damaging opponent and all credited opponents, even if not the killer."""
    hero = death.victim
    killer = death.killer
    if killer not in teams or teams[killer] == teams[hero]:
        return "no_enemy_killer"
    if not any(
        tick == death.tick and other == killer and incoming and at == death.second
        for at, tick, other, incoming, _, _ in contacts
    ):
        return "missing_kill_hit"
    sources = {killer, *death.assists}
    reasons = set()
    recent = set()
    after = set()
    via_switch = set()
    via_lane = set()
    for at, tick, other, incoming, start, proof in contacts:
        if tick > death.tick or at > death.second:
            continue
        if t - 8 <= at < t and not any(
            tick <= d.tick and d.second <= t for u in (other, hero) for d in deaths.get(u, ())
        ):
            recent.add(other)
        if not incoming or at < t:
            continue
        sources.add(other)
        after.add(other)
        label, code, active = proof
        if start < t:
            # No gap >8s or intervening death within this segment.
            reasons.add("continuation")
        elif (
            label == "non_gank"
            and code == "same_lane"
            and lanes.get(hero) is not None
            and lanes[hero] == lanes.get(other)
        ):
            reasons.add("lane")
            via_lane.add(other)
        elif label == "non_gank" and code in ("target_switch", "active_team_fight") and active:
            reasons.add("existing_fight")
            via_switch.add(other)
        else:
            return "unexplained_contact"
    if any(h not in teams or teams[h] == teams[hero] for h in sources):
        return "invalid_source"
    if sources - after - recent:
        return "unexplained_assist"
    if any(t <= d.second < death.second for h in sources for d in deaths.get(h, ())):
        return "source_life_changed"
    # A target switch is only evidence of an existing opponent when the
    # participant was already connected before t, not merely before the kill.
    if via_switch or (recent and via_lane):
        prior = same_fight(hero, t, history, deaths)
        if (via_switch | via_lane) - prior:
            return "unverified_reinforcement"
    # Without a prior fight, only accept an ordinary lane duel. A second
    # unconfirmed opponent can be a later reinforcement.
    if not recent and len(via_lane) > 1:
        return "unverified_reinforcement"
    return "+".join(sorted(reasons))


def audit_deaths(mid, hero, t, frames, life, stuck, deaths, history, blocked, teams, lanes, stages):
    contacts = history[hero]
    death_times = np.array([death.second for death in deaths[hero]])
    previous = -np.inf
    for death in deaths[hero]:
        s = death.second
        lo, hi = np.searchsorted(t, [s - 30, s])
        recent = [x for x in contacts if s - 38 <= x[0] <= s and x[1] <= death.tick]
        for i in range(lo, hi):
            sec = int(t[i])
            if previous >= sec:
                continue
            if any(end >= sec and start <= sec + 30 for start, end in blocked[hero]):
                reason = "gank_or_uncertain"
            elif np.count_nonzero((death_times > sec) & (death_times <= sec + 30)) != 1:
                reason = "multiple_deaths"
            elif life[ceil(s * 2)] != life[2 * sec] or stuck[2 * sec + 61] != stuck[2 * sec - 59]:
                reason = "state_gap_or_freeze"
            else:
                reason = source_check(sec, death, recent, teams, lanes, deaths, history)
            # 死亡本身不能证明突袭。所有来源均可由持续交战、同线对抗或已有团战解释时才接纳为负例。
            ok = all(x in ("continuation", "lane", "existing_fight") for x in reason.split("+"))
            active = any(sec - 8 <= x[0] < sec for x in recent)
            yield (
                mid,
                hero,
                sec,
                int(frames[i]),
                int(stages[i]),
                active,
                death.tick,
                s,
                death.killer,
                reason,
                ok,
            )
        previous = s


def eligibility(t, life, stuck, events):
    """Assign the earliest eligible Gank, excluding every unresolved contact from negatives."""
    # 把决策秒数转为半秒下标，利用前缀和检查历史及预测区间内是否存在缺行、死亡或停滞。
    step = 2 * t
    usable = (stuck[step + 61] == stuck[step - 59]) & (life[step + 1] == life[step])
    negative = usable & (life[step + 61] == life[step])
    positive = np.full(len(t), -1, dtype=int)
    lead = np.zeros(len(t))
    for j, (s, e, label, _) in enumerate(events):
        # 未决交战也要排除出负例池。只有确认的突袭才可标正，预测区间为 (t, t+30]。
        negative &= (t > e) | (t + 30 < s)
        if label != "gank":
            continue
        lo, hi = np.searchsorted(t, [s - 30, s])
        if hi <= lo:
            continue
        idx = np.arange(lo, hi)
        # 按首击时间从早到晚分配标签，同一决策只关联当前生命内最早的一次合格突袭。
        idx = idx[usable[idx] & (positive[idx] == -1) & (life[ceil(2 * s)] == life[step[idx]])]
        positive[idx] = j
        lead[idx] = s - t[idx]
    if (negative & (positive >= 0)).any():
        raise ValueError("Positive and negative decisions overlap")
    return negative | (positive >= 0), positive, lead


def extract(mid, inputs, windows):
    hits, kills, states, roster, waves, buildings = inputs
    if windows.is_empty() or set(windows["match_id"]) != {mid}:
        raise ValueError(f"Window identity mismatch in {mid}")
    midgame, late = phase_change(buildings)
    events = label_match_v2(mid, hits, kills, states, roster, waves, buildings)
    index = KillIndex(kills)
    blocked, history = evidence(hits, index, events)
    teams = dict(roster.select("hero_id", "team_num").iter_rows())
    lanes = dict(roster.select("hero_id", "start_lane").iter_rows())
    by_hero = defaultdict(list)
    for hero, start, end, label, eid in events.select(
        "victim_id", "start_s", "end_s", "auto_label", "event_id"
    ).iter_rows():
        if label != "non_gank":
            by_hero[hero].append((start, end, label, eid))
    combat = defaultdict(list)
    for at, a, v in (
        hits.select("match_s", "attacker_hero_id", "victim_hero_id").sort("match_s").iter_rows()
    ):
        combat[a].append(at)
        combat[v].append(at)
    state_by = states.sort("match_s").partition_by("hero_id", as_dict=True)
    batches, deaths = [], []
    for (h,), sub in (
        windows.sort("hero_id", "decision_s").partition_by("hero_id", as_dict=True).items()
    ):
        t = sub["decision_s"].to_numpy()
        if t[0] < 30 or (np.diff(t) <= 0).any():
            raise ValueError(f"Invalid decision clock in {mid}/{h}")
        frames = sub["frame_index"].to_numpy()
        life, stuck = invalid_frames(state_by[h,], int(2 * t[-1] + 61))
        stages = np.where(t >= late, 2, (t >= midgame).astype(int))
        deaths.extend(
            audit_deaths(
                mid, h, t, frames, life, stuck, index.deaths, history, blocked, teams, lanes, stages
            )
        )
        ev = sorted(by_hero[h])
        use, pos, lead = eligibility(t, life, stuck, ev)
        if not use.any():
            continue
        # 只统计决策前 8 秒内的交战。该状态和比赛进程一起用于负例分层。
        active = np.searchsorted(combat[h], t) > np.searchsorted(combat[h], t - 8)
        batches.append(
            pl.DataFrame(
                {
                    "match_id": mid,
                    "hero_id": h,
                    "decision_s": t[use],
                    "frame_index": frames[use],
                    "stage": stages[use],
                    "in_combat": active[use],
                    "event_id": [ev[i][3] if i != -1 else None for i in pos[use]],
                    "lead": lead[use],
                    "lead_group": np.ceil(lead[use] / 10).astype(int),
                },
                schema_overrides={"match_id": pl.Int32, "hero_id": pl.Int32, "event_id": pl.String},
            )
        )
    if not batches:
        raise ValueError(f"No eligible windows in {mid}")
    data = pl.concat(batches)
    audit = pl.DataFrame(deaths, schema=DEATH_SCHEMA, orient="row")
    # Death decisions always replace potentially stale alive-state negatives.
    live = data.filter(pl.col("lead_group") == 0).join(
        audit, on=KEY, how="anti", maintain_order="left"
    )
    # 用审核通过的普通死亡补回负例，无法解释的助攻或增援仍然排除。
    ordinary = (
        audit.filter("eligible")
        .with_columns(
            pl.lit(None, pl.String).alias("event_id"),
            pl.lit(0.0, pl.Float64).alias("lead"),
            pl.lit(0, pl.Int64).alias("lead_group"),
        )
        .select(data.columns)
    )
    pool = pl.concat([data.filter(pl.col("lead_group") > 0), live, ordinary])
    if (
        pool.is_empty()
        or pool.select(KEY).is_duplicated().any()
        or pool.select(SCORE_KEYS).is_duplicated().any()
        or audit.select(KEY).is_duplicated().any()
    ):
        raise ValueError(f"Empty or duplicate decisions in {mid}")
    return pool


def _decision_frames(times):
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected strictly increasing, finite replay times")
    # 整秒决策必须同时具备 60 帧历史和完整的未来 30 秒，避免将比赛结束后的未知结果判为安全。
    past = HISTORY_FRAMES - 1
    future = FPS * MAX_LEAD_S
    indices = np.arange(past, len(times) - future)
    gaps = np.r_[0, np.cumsum(np.diff(times) != 1 / FPS)]
    return indices[
        (times[indices] == np.floor(times[indices]))
        & (gaps[indices - past] == gaps[indices + future])
    ]
