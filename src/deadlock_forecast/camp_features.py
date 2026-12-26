"""Extract public camp occupancy from neutral changes and same-tick damage."""

import numpy as np
import polars as pl

from .map_features import MAX_CAMPS


def lethal_hits(live: pl.DataFrame, damage: pl.DataFrame) -> pl.DataFrame:
    """Infer lethal hits from the last observed positive HP, never a later respawn.

    Boon also reports victim class 6 for sacrifice machines. Only consider hits
    on previously observed neutrals. victim_health_new is zero even on ordinary
    neutral hits. A live snapshot on the same tick overrides a damage estimate.
    """
    attacks = (
        damage.filter((pl.col("victim_class") == 6) & (pl.col("damage") > 0))
        .select(
            pl.col("tick").cast(pl.Int64),
            pl.col("victim_entity_id").cast(pl.Int64).alias("entity_id"),
            "damage",
        )
        .group_by("entity_id", "tick")
        .agg(pl.col("damage").sum())
        .sort("tick")
    )
    # 逐实体向过去查最近的正血量。若伤害与存活记录同一时刻出现，以存活记录为准。
    observations = live.select("entity_id", "health", "tick", last=pl.col("tick")).sort("tick")
    return (
        attacks.join_asof(
            observations, by="entity_id", on="tick", strategy="backward", check_sortedness=False
        )
        .filter((pl.col("last") < pl.col("tick")) & (pl.col("damage") >= pl.col("health")))
        .unique(["entity_id", "last"], keep="first", maintain_order=True)
    )


def build_camp_features(neutrals, damage, frame_ticks):
    """Emit one bit per observed spawn group, plus validity. Never expose HP to the model."""
    times = np.asarray(frame_ticks, dtype=np.int64)
    if times.ndim != 1 or not len(times) or (np.diff(times) <= 0).any():
        raise ValueError("Expected a strictly increasing tick clock")
    live = (
        neutrals.filter(
            (pl.col("team_num") == 4) & (pl.col("health") > 0) & (pl.col("tick") <= int(times[-1]))
        )
        .select(pl.col("tick", "entity_id").cast(pl.Int64), "x", "y", "health")
        .sort("tick", "entity_id")
    )
    if live.select("tick", "entity_id").is_duplicated().any():
        raise ValueError("Ambiguous neutral observation")
    hits = lethal_hits(live, damage.filter(pl.col("tick") <= int(times[-1])))
    # First appearances in the same engine tick form one spawn group. Tick
    # boundaries separate nearby camps even when they overlap on different floors.
    first = live.unique("entity_id", keep="first", maintain_order=True)
    groups = first.partition_by("tick", maintain_order=True)
    if len(groups) > MAX_CAMPS:
        raise ValueError("Too many neutral spawn groups")
    xy = np.zeros((len(groups), 2), dtype=np.float32)
    known = np.zeros((len(times), len(groups)), dtype=bool)
    available = np.zeros_like(known)
    life_ticks = {
        key[0]: part["tick"].to_numpy()
        for key, part in live.partition_by("entity_id", as_dict=True).items()
    }
    deaths = {
        key[0]: part["tick"].to_numpy()
        for key, part in hits.partition_by("entity_id", as_dict=True).items()
    }
    for j, group in enumerate(groups):
        spawn = group.select("x", "y").to_numpy().astype(np.float64)
        center = spawn.mean(axis=0)
        if not np.isfinite(spawn).all() or np.linalg.norm(spawn - center, axis=1).max() > 700:
            raise ValueError("Non-local or invalid neutral spawn group")
        xy[j] = center
        # 只从首次刷新开始标记营地状态已知。组内任一野怪仍存活就点亮营地，模型不接收其血量。
        known[:, j] = times >= group["tick"][0]
        for entity in group["entity_id"]:
            alive = life_ticks[entity]
            dead = deaths.get(entity, np.empty(0, dtype=np.int64))
            # Compare only the last live update and last lethal tick at or before
            # each decision. Respawn reuses the entity ID and may occur at any time.
            if not len(dead):
                available[:, j] |= times >= alive[0]
                continue
            last_live = np.searchsorted(alive, times, side="right") - 1
            last_dead = np.searchsorted(dead, times, side="right") - 1
            available[:, j] |= (last_live >= 0) & (
                (last_dead < 0) | (alive[last_live] > dead[last_dead])
            )
    return {"camp_xy": xy, "camp_mask": known, "camp_available": available}
