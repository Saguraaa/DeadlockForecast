"""Inputs shared by position pretraining, A2 optimization and validation."""

import hashlib
import json
from pathlib import Path

import polars as pl

SCORE_KEYS = ["match_id", "hero_id", "frame_index"]
LABEL = "will_be_attacked"
POLICY = "v2-fight-site"
CONTRACT = {
    "observation_version": 2,
    "supervision_version": 2,
    "hero_map": True,
    "map_version": "map-v1",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_rows(path: Path):
    games = pl.read_csv(path, columns=["match_id", "cohort", "split"]).sort("match_id")
    if (
        not games.schema["match_id"].is_integer()
        or any(games.null_count().row(0))
        or games["match_id"].n_unique() != len(games)
        or (games["match_id"] <= 0).any()
        or set(games["split"]) != {"train", "validation"}
        or not set(games["cohort"]) <= {"original", "public"}
    ):
        raise ValueError("Expected disjoint train/validation matches with one cohort per match")
    return tuple(games.filter(pl.col("split") == split) for split in ("train", "validation"))


def scope_for(train, validation):
    # 把比赛划分的指纹和观测版本一起写入检查点，微调与验证时据此核对数据来源。
    data = pl.concat([train, validation]).write_csv().encode()
    return {**CONTRACT, "inputs_sha256": hashlib.sha256(data).hexdigest()}


def decisions(path: Path, split: str, games: pl.DataFrame) -> pl.DataFrame:
    # 读取决策键、标签和必要权重。距首击的时间等事后信息只用于抽样，不作为网络输入。
    columns = [*SCORE_KEYS, "decision_s", "cohort", "split", LABEL]
    if split == "train":
        columns.append("loss_weight")
    rows = pl.read_parquet(path, columns=columns)
    if (
        rows.is_empty()
        or any(rows.null_count().row(0))
        or not all(rows.schema[key].is_integer() for key in SCORE_KEYS)
        or (rows["frame_index"] < 0).any()
        or (rows["decision_s"] < 30).any()
        or not rows["decision_s"].is_finite().all()
        or not (rows["decision_s"] % 1 == 0).all()
        or rows.select(SCORE_KEYS).is_duplicated().any()
        or set(rows[LABEL].unique()) != {0, 1}
        or set(rows["split"]) != {split}
    ):
        raise ValueError(f"Invalid {split} keys, clock or binary labels in {path.name}")
    # 单轮抽样可能跳过部分训练比赛，验证表则必须覆盖清单中的每场验证比赛。
    actual = set(rows.select("match_id", "cohort").unique().iter_rows())
    expected = set(games.select("match_id", "cohort").iter_rows())
    if not actual <= expected or (split == "validation" and actual != expected):
        raise ValueError(f"Unexpected or missing {split} matches")
    if split == "train":
        weights = rows["loss_weight"]
        if not weights.is_finite().all() or not (weights > 0).all():
            raise ValueError("Training weights must be positive and finite")
    return rows


def table_digest(paths) -> str:
    files = {path.name: digest(path) for path in paths}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
