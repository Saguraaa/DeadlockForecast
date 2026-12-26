"""Stratified event sampling and per-event weight normalization."""

from collections import defaultdict

import numpy as np
import polars as pl

from .protocol import LABEL, SCORE_KEYS

SEED = 182
GROUPS = [(stage, combat) for stage in range(3) for combat in (False, True)]
STAGES = ["fewer_than_two_lanes", "two_or_more_lanes", "one_team_lost_all_walkers"]


def sample(pool, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch]))
    p = pool.filter(pl.col("lead_group") > 0)
    p = p[rng.permutation(len(p))].unique(
        ["event_id", "lead_group"], keep="first", maintain_order=True
    )
    p = p.with_columns((1 / pl.len().over("event_id")).alias("event_weight"))
    used = defaultdict(set)
    stats = []
    tables = [p]
    for stage, combat in GROUPS:
        pick = (pl.col("stage") == stage) & (pl.col("in_combat") == combat)
        ps = p.filter(pick)
        target = 2 * len(ps)
        ns = pool.filter(pick & (pl.col("lead_group") == 0))
        take = []
        mid, h, t = [ns[k].to_numpy() for k in ("match_id", "hero_id", "decision_s")]
        for i in rng.permutation(len(ns)):
            if len(take) >= target:
                break
            times = used[mid[i], h[i]]
            if all(abs(t[i] - s) >= 30 for s in times):
                take.append(int(i))
                times.add(t[i])
        chosen = ns[take]
        tables.append(chosen.with_columns(pl.lit(None, dtype=pl.Float64).alias("event_weight")))
        stats.append(
            {
                "epoch": epoch,
                "stage": STAGES[stage],
                "combat": combat,
                "positives": len(ps),
                "negative_pool": len(ns),
                "requested": target,
                "selected": len(chosen),
                "deficit": target - len(chosen),
                "pos_matches": ps["match_id"].n_unique(),
                "neg_matches": chosen["match_id"].n_unique(),
            }
        )
    out = pl.concat(tables)

    return out, stats


def training_table(rows, cohorts, *, event_scale):
    """Each event has unit mass before normalizing to a mean loss weight of one."""
    pos = pl.col("lead_group") > 0
    return rows.with_columns(
        pl.col("match_id").replace_strict(cohorts, return_dtype=pl.String).alias("cohort"),
        pl.lit("train").alias("split"),
        pos.cast(pl.Int8).alias(LABEL),
        pl.when(pos).then(pl.col("lead")).alias("lead_s"),
        pl.when(pos).then(pl.col("event_weight") * event_scale).otherwise(1.0).alias("loss_weight"),
    ).drop("lead")


def check_epoch(table, *, n_events, n_pos):
    pos = table.filter(pl.col(LABEL) == 1)
    neg = table.filter(pl.col(LABEL) == 0)
    event_mass = pos.group_by("event_id").agg(pl.col("event_weight", "loss_weight").sum())
    gap = (
        neg.sort("decision_s")
        .select(pl.col("decision_s").diff().over("match_id", "hero_id").min())
        .item()
    )
    strata = table.group_by("stage", "in_combat").agg(
        complete=(pl.len() == pl.col(LABEL).sum() * 3)
    )
    if (
        len(table) != 3 * n_pos
        or len(pos) != n_pos
        or len(neg) != 2 * n_pos
        or table.select(SCORE_KEYS).is_duplicated().any()
        or len(event_mass) != n_events
        or pos["event_id"].null_count()
        or pos.select("event_id", "lead_group").is_duplicated().any()
        or not np.allclose(event_mass["event_weight"].to_numpy(), 1.0)
        or not np.allclose(event_mass["loss_weight"].to_numpy(), n_pos / n_events)
        or not np.allclose(
            pos["loss_weight"].to_numpy(), pos["event_weight"].to_numpy() * (n_pos / n_events)
        )
        or not np.isclose(pos["loss_weight"].sum(), n_pos)
        or not np.all(neg["loss_weight"].to_numpy() == 1.0)
        or neg["event_id"].null_count() != len(neg)
        or neg["lead_s"].null_count() != len(neg)
        or (gap is not None and gap < 30)
        or not strata["complete"].all()
    ):
        raise ValueError("Training epoch failed sampling or weighting checks")
