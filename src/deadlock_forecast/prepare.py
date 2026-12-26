"""Build position targets, observer frames and fight-site tables from local demos."""

import numpy as np
import polars as pl

from .camp_features import build_camp_features
from .fight_site import _decision_frames, extract
from .protocol import LABEL
from .replay_windows import build_frames
from .sampling import check_epoch, sample, training_table


def from_demo(path):
    from .boon_replay import (
        Demo,
        read_buildings,
        read_roster,
        read_waves,
        sample_seconds,
        sample_ticks,
    )

    demo = Demo(str(path), preload=False)
    match = int(demo.match_id)
    roster = read_roster(demo)
    clock = sample_seconds(demo)
    ticks = sample_ticks(demo)

    def timed(table):
        seconds = [demo.tick_to_match_seconds(t) for t in table["tick"]]
        return table.with_columns(pl.Series("match_s", seconds, dtype=pl.Float64))

    raw = timed(demo.snapshots("player_ticks", ticks=ticks))
    states = raw.select("tick", "match_s", "hero_id", "x", "y", "health", "max_health", "is_alive")
    economy = raw.select("match_s", "hero_id", pl.col("gold_net_worth").alias("souls"))
    icons = timed(demo.enemy_minimap_ticks(ticks=ticks))
    if icons.n_unique(["tick", "target_hero_id"]) != 12 * len(ticks):
        raise ValueError("Incomplete minimap coverage")
    troopers = demo.snapshots("troopers", ticks=sorted({*clock["tick"], demo.game_over_tick}))
    waves = read_waves(troopers, clock)
    buildings = read_buildings(demo, troopers)
    demo.load("kills", "damage")
    in_game = pl.col("tick").is_between(demo.game_start_tick, demo.game_over_tick)
    kills = timed(demo.kills.filter(in_game))
    damage = demo.damage.filter(in_game)
    teams = dict(roster.select("hero_id", "team_num").iter_rows())
    attacker = pl.col("attacker_hero_id").replace_strict(teams, default=None)
    victim = pl.col("victim_hero_id").replace_strict(teams, default=None)
    hits = timed(damage.filter((attacker != victim) & (pl.col("damage") > 0)))
    frames = build_frames(roster, states, icons, waves, buildings, economy=economy, kills=kills)
    frames["match_id"] = np.array(match)
    frames.update(build_camp_features(demo.neutrals, damage, ticks))
    times = frames["times"]
    positions = _decision_frames(times)
    windows = (
        pl.DataFrame({"frame_index": positions, "decision_s": times[positions].astype(np.int64)})
        .join(
            states.filter("is_alive", pl.col("x").is_finite(), pl.col("y").is_finite()).select(
                "hero_id", pl.col("match_s").alias("decision_s")
            ),
            left_on=pl.col("decision_s").cast(pl.Float64),
            right_on="decision_s",
        )
        .select(
            pl.lit(match).alias("match_id"),
            "hero_id",
            pl.col("decision_s").cast(pl.Int64),
            "frame_index",
        )
    )
    pool = extract(match, (hits, kills, states, roster, waves, buildings), windows)
    return match, frames, states.select("match_s", "hero_id", "x", "y", "is_alive"), pool


def write_tables(folder, training, validation, epochs):
    positives = training.filter(pl.col("lead_group") > 0)
    n_events = positives["event_id"].n_unique()
    n_pos = positives.n_unique(["event_id", "lead_group"])
    if (
        not n_events
        or not validation["lead_group"].gt(0).any()
        or not validation["lead_group"].eq(0).any()
    ):
        raise ValueError("Need eligible Ganks and negatives in both splits. Add more replays.")
    cohorts = dict.fromkeys(training["match_id"].unique(), "public")
    for epoch in range(epochs):
        rows, stats = sample(training, epoch)
        shortages = [group for group in stats if group["deficit"]]
        if shortages:
            raise ValueError(f"Insufficient negatives. Add more training matches. {shortages}")
        table = training_table(rows, cohorts, event_scale=n_pos / n_events)
        check_epoch(table, n_events=n_events, n_pos=n_pos)
        table.write_parquet(folder / f"train_{epoch:02}.parquet")

    natural = (
        validation.with_columns(
            pl.lit("public").alias("cohort"),
            pl.lit("validation").alias("split"),
            (pl.col("lead_group") > 0).cast(pl.Int8).alias(LABEL),
            pl.when(pl.col("lead_group") > 0).then(pl.col("lead")).alias("lead_s"),
        )
        .drop("lead")
        .sort("match_id", "hero_id", "frame_index")
    )
    natural.write_parquet(folder / "validation_natural.parquet")


def prepare(args):
    matches, pools = {}, {}
    for split, directory in (("train", args.train), ("validation", args.validation)):
        games = []
        paths = sorted(directory.glob("*.dem"))
        if not paths:
            raise ValueError(f"No .dem files in {directory}")
        for i, path in enumerate(paths, start=1):
            match, frames, states, pool = from_demo(path)
            if match <= 0 or match in matches:
                raise ValueError("Invalid or duplicate match in train/validation inputs")
            matches[match] = split
            games.append(pool)
            features = args.out / "features" / "public" / str(match)
            targets = args.out / "boon" / "public" / str(match)
            features.mkdir(parents=True)
            targets.mkdir(parents=True)
            np.savez_compressed(features / "frames.npz", **frames)
            states.write_parquet(targets / "states.parquet")
            print(f"{split} {i}/{len(paths)}: {len(pool)} eligible decisions", flush=True)
        pools[split] = pl.concat(games).sort("match_id", "hero_id", "decision_s")

    write_tables(args.out, pools["train"], pools["validation"], args.epochs)
    pl.DataFrame(
        {
            "match_id": list(matches),
            "split": list(matches.values()),
            "cohort": "public",
        }
    ).sort("match_id").write_csv(args.out / "matches.csv")
