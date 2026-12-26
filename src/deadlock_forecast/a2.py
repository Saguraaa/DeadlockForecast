"""A2 optimization, full-window predictions and cache verification."""

from time import perf_counter

import polars as pl
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .protocol import SCORE_KEYS
from .st_data import DefenseDataset

LEARNING_RATE = 1e-3
A2_BLOCK_LR = 1e-5
OBSERVATION_COLUMNS = (*SCORE_KEYS, "decision_s", "cohort")


def index_observations(rows_list):
    """Map row positions to deduplicated public observations without reordering rows."""
    # 同一决策可能在多轮出现。只合并观测，按原行序保留各轮索引，标签和权重由各轮独立读取。
    observations = [rows.select(OBSERVATION_COLUMNS) for rows in rows_list]
    unique = pl.concat(observations, how="vertical_relaxed").unique(maintain_order=True)
    if any(unique.null_count().row(0)) or not unique["decision_s"].is_finite().all():
        raise ValueError("Observation keys, cohort and decision time must be present and finite")
    if unique.select(SCORE_KEYS).is_duplicated().any():
        raise ValueError("A decision key has conflicting cohort or decision time")
    lookup = unique.select(SCORE_KEYS).with_row_index("feature_index")
    indices = []
    for rows in observations:
        keys = rows.select(pl.col(key).cast(lookup.schema[key]) for key in SCORE_KEYS)
        mapped = keys.join(lookup, on=SCORE_KEYS, how="left", validate="m:1", maintain_order="left")
        if mapped.height != rows.height or mapped["feature_index"].null_count():
            raise ValueError("Could not map every row to exactly one observation")
        indices.append(torch.from_numpy(mapped["feature_index"].cast(pl.Int64).to_numpy().copy()))
    return unique, indices


def weighted_bce(logits, labels, weights):
    # 先逐样本计算二元交叉熵，再乘事件权重。权重已在抽样阶段归一化，这里按样本数取平均。
    return (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights).mean()


def optimizer_for(model):
    # 校验可训练参数和 Dropout 的状态，防止加载权重后意外解冻编码器前部。
    block = list(model.encoder.blocks[-1].parameters())
    head = list(model.head.parameters())
    trainable = {id(param) for param in model.parameters() if param.requires_grad}
    if trainable != {id(param) for param in (*block, *head)}:
        raise ValueError("A2 must train exactly the head and fourth spatiotemporal block")
    model.train()
    if model.encoder.training or any(layer.training for layer in model.encoder.blocks[:-1]):
        raise ValueError("Frozen encoder layers must stay in eval mode")
    if not model.head.training or not model.encoder.blocks[-1].training:
        raise ValueError("A2 head and fourth spatiotemporal block must be in train mode")
    # 新分类头使用 1e-3，已预训练的末块使用 1e-5，限制微调初期对原表示的改动。
    return torch.optim.AdamW(
        [{"params": head, "lr": LEARNING_RATE}, {"params": block, "lr": A2_BLOCK_LR}]
    )


def fit_batch(model, optimizer, cache, indices, labels, weights, device, micro_batch_size):
    batch_rows = len(indices)
    if batch_rows == 0 or len(labels) != batch_rows or len(weights) != batch_rows:
        raise ValueError("Effective batch inputs must contain the same nonzero row count")
    # 一个有效批量只清零和更新一次。拆分微批次可以降低每次反向传播的显存峰值。
    optimizer.zero_grad(set_to_none=True)
    loss_total = torch.zeros((), device=device)
    for start in range(0, batch_rows, micro_batch_size):
        micro = slice(start, start + micro_batch_size)
        logits = model(cache.batch(indices[micro]))
        micro_labels = labels[micro].to(device)
        loss = weighted_bce(logits, micro_labels, weights[micro].to(device))
        # 微批损失是均值，按实际行数占比累加梯度，避免最后一个较小的微批次被赋予过高权重。
        scaled = loss * (len(micro_labels) / batch_rows)
        scaled.backward()
        loss_total += scaled.detach()
    if not loss_total.isfinite().item():
        raise ValueError("A2 effective-batch loss is not finite")
    # 阈值为正无穷，只检查梯度范数是否有限，不缩放正常梯度。
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], float("inf"), error_if_nonfinite=True
    )
    optimizer.step()
    return loss_total


def fit_epoch(
    model,
    optimizer,
    cache,
    indices,
    rows,
    device,
    batch_size,
    generator,
    *,
    micro_batch_size,
    progress=None,
):
    if len(indices) != rows.height or not rows.height:
        raise ValueError("Training rows and observation indices must align")
    model.train()
    labels = torch.tensor(rows["will_be_attacked"].to_numpy(), dtype=torch.float32)
    weights = torch.tensor(rows["loss_weight"].to_numpy(), dtype=torch.float32)
    # 用同一排列提取观测、标签和权重，保持三者一一对应。
    order = torch.randperm(rows.height, generator=generator)
    total = torch.zeros((), device=device)
    started = perf_counter()
    for update, positions in enumerate(order.split(batch_size), start=1):
        loss = fit_batch(
            model,
            optimizer,
            cache,
            indices[positions],
            labels[positions],
            weights[positions],
            device,
            micro_batch_size,
        )
        total += loss * len(positions)
        if progress is not None and (
            update == 1 or update % 50 == 0 or update * batch_size >= rows.height
        ):
            processed = min(update * batch_size, rows.height)
            progress(
                "train_batch",
                updates=update,
                rows=processed,
                elapsed_s=perf_counter() - started,
                loss=total.item() / processed,
            )
    return total.item() / rows.height


def projected_logits(model, cache, indices, device):
    # 重叠窗口共享逐帧投影，各窗口仍单独计算因果注意力，保留各自的历史范围。
    tokens, bias, mask, observer = cache.projected(indices, model.encoder)
    final = model.encoder.encode_window(tokens, bias, mask)[:, -1]
    return model.head(final[torch.arange(final.shape[0], device=device), observer]).squeeze(-1)


@torch.inference_mode()
def score_rows(model, cache, indices, rows, device, batch_size, progress=None):
    if len(indices) != rows.height or not rows.height:
        raise ValueError("Validation rows and observation indices must align")
    model.eval()
    # 相邻时刻的窗口重叠较多，排序后可复用更多帧。写回时用原行号对齐验证标签。
    order = rows.select(SCORE_KEYS).with_row_index("row").sort(SCORE_KEYS)["row"].cast(pl.Int64)
    positions = torch.from_numpy(order.to_numpy().copy())
    scores = torch.empty(rows.height, dtype=torch.float32)
    started = perf_counter()
    for batch, selected in enumerate(positions.split(batch_size), start=1):
        scores[selected] = projected_logits(model, cache, indices[selected], device).cpu()
        if progress is not None and (
            batch == 1 or batch % 100 == 0 or batch * batch_size >= rows.height
        ):
            progress(
                "validation_batch",
                batches=batch,
                rows=min(batch * batch_size, rows.height),
                elapsed_s=perf_counter() - started,
            )
    if not scores.isfinite().all():
        raise ValueError("A2 validation scores contain nonfinite values")
    return rows.select(SCORE_KEYS).with_columns(pl.Series("score", scores.numpy()))


@torch.inference_mode()
def check_observations(root, model, cache, rows, indices, device):
    model.eval()
    # 以直接读取的窗口为参照，逐项验证稀疏缓存还原的输入，再比较两种推理路径的分数。
    batch = next(iter(DataLoader(DefenseDataset(root, rows), batch_size=rows.height)))
    batch_keys = list(zip(*(batch.pop(key).tolist() for key in SCORE_KEYS), strict=True))
    if batch_keys != rows.select(SCORE_KEYS).rows():
        raise ValueError("A2 smoke-check keys drifted in the original observation path")
    batch.pop("label")
    original = {k: v.to(device) for k, v in batch.items()}
    cached = cache.batch(indices)
    for key, value in original.items():
        torch.testing.assert_close(cached[key], value, rtol=0, atol=0)
    reference = model(original)
    torch.testing.assert_close(model(cached), reference, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(
        projected_logits(model, cache, indices, device), reference, rtol=2e-4, atol=2e-4
    )
