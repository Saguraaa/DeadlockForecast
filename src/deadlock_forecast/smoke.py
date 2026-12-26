"""Small synthetic two-match exercise of both training stages."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from .protocol import LABEL
from .replay_windows import build_frames
from .train import load_a2


def synthetic_data(root):
    """Create two synthetic games with a single five-second pretraining cutoff each."""
    times = np.arange(70) / 2
    roster = pl.DataFrame({"hero_id": np.arange(1, 13), "team_num": [2] * 6 + [3] * 6})
    rows = pl.DataFrame({"match_s": times}).join(roster, how="cross")
    states = rows.with_columns(
        x=pl.col("match_s") * 10 + pl.col("hero_id") * 200,
        y=pl.col("hero_id") * 100.0,
        health=pl.lit(50),
        max_health=pl.lit(100),
        is_alive=pl.lit(True),
    )
    icons = rows.select(
        "match_s",
        target_hero_id="hero_id",
        target_team="team_num",
        observer_team=5 - pl.col("team_num"),
        tick=(pl.col("match_s") * 64).cast(pl.Int64),
        visible_on_map=pl.col("match_s") < 15,
        map_x=pl.lit(140),
        map_y=pl.lit(150),
        last_seen_tick=pl.lit(14 * 64),
        last_seen_x=pl.lit(140),
        last_seen_y=pl.lit(150),
    )
    for match, split in [(1, "train"), (2, "validation")]:
        game = states.with_columns(x=pl.col("x") * match)
        frames = build_frames(roster, game, icons, pl.DataFrame(), pl.DataFrame())
        frame_dir = root / "features" / "public" / str(match)
        frame_dir.mkdir(parents=True)
        np.savez_compressed(
            frame_dir / "frames.npz",
            **frames,
            match_id=match,
            camp_xy=np.array([[300, 500]], dtype=np.float32),
            camp_available=np.ones((len(times), 1), dtype=bool),
            camp_mask=np.ones((len(times), 1), dtype=bool),
        )
        state_dir = root / "boon" / "public" / str(match)
        state_dir.mkdir(parents=True)
        game.write_parquet(state_dir / "states.parquet")
        decisions = pl.DataFrame(
            {
                "match_id": match,
                "hero_id": [1, 8],
                "frame_index": [60, 62],
                "decision_s": [30, 31],
                "cohort": "public",
                "split": split,
                LABEL: [0, 1],
            }
        )
        if split == "train":
            decisions.with_columns(loss_weight=pl.lit(1.0)).write_parquet(root / "train_00.parquet")
        else:
            decisions.write_parquet(root / "validation_natural.parquet")
    pl.DataFrame(
        {"match_id": [1, 2], "cohort": "public", "split": ["train", "validation"]}
    ).write_csv(root / "matches.csv")


def smoke():
    from .__main__ import main

    torch.set_num_threads(min(2, torch.get_num_threads()))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        synthetic_data(root)
        base = ["--data", tmp, "--device", "cpu"]
        pre, fit, verify = [root / name for name in ("position", "a2", "verify")]
        main(["pretrain", *base, "--out", str(pre), "--epochs", "1", "--batch-size", "1"])
        main(
            [
                "train",
                *base,
                "--out",
                str(fit),
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--micro-batch-size",
                "1",
                "--checkpoint",
                str(pre / "model.pt"),
            ]
        )
        main(["evaluate", *base, "--out", str(verify), "--checkpoint", str(fit / "model.pt")])
        first = pl.read_parquet(fit / "validation-best.parquet")
        second = pl.read_parquet(verify / "validation.parquet")
        if not first.equals(second):
            raise ValueError("Re-loaded validation scores differ")
        scope = json.loads((fit / "config.json").read_text(encoding="utf-8"))["scope"]
        torch.manual_seed(0)
        before = load_a2(pre / "model.pt", scope, initialize=True)
        after = load_a2(fit / "model.pt", scope, initialize=False)
        changed = set()
        for name, param in before.named_parameters():
            if not torch.equal(param, after.get_parameter(name)):
                if not param.requires_grad:
                    raise ValueError(f"Frozen parameter changed: {name}")
                changed.add("head" if name.startswith("head.") else "block")
        if changed != {"head", "block"}:
            raise ValueError("A2 optimizer did not update both trainable parameter groups")
    print("Synthetic CPU smoke passed: pretraining, A2 head + fourth block, frozen layers, reload.")
