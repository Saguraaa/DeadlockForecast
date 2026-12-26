"""Position pretraining, weighted A2 fine-tuning and natural validation."""

import json

import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from . import a2
from .protocol import LABEL, POLICY, decisions, digest, scope_for, split_rows, table_digest
from .st_a2_frames import build_cache
from .st_data import PretrainDataset
from .st_model import STDefense, STPretrainer, pretrain_loss


def record(args, **values):
    # 每轮追加一条结构化记录，保留未入选轮次，便于复核训练曲线和选轮依据。
    line = json.dumps(values, allow_nan=False)
    print(line, flush=True)
    with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as output:
        output.write(line + "\n")


def save(args, model, **fields):
    # 先完整写入临时文件再替换最佳权重，写入中断时仍能使用上一份检查点。
    target = args.out / "model.pt"
    temp = target.with_suffix(".tmp")
    torch.save({"version": 2, "model": model.state_dict(), **fields}, temp)
    temp.replace(target)


def position_pass(args, model, games, epoch, optimizer=None):
    # 训练和验证共用位置损失。只有传入优化器时才启用梯度与参数更新。
    train = optimizer is not None
    dataset = PretrainDataset(args.data, games, seed=args.seed, diagnostics=not train)
    dataset.set_epoch(epoch)
    loader = DataLoader(dataset, batch_size=args.batch_size)
    model.train(train)
    total = batches = 0
    for batch in loader:
        # 整批都没有有效位置标签时跳过，避免把缺少监督误计为零损失。
        if not batch["target_mask"].any():
            continue
        batch = {k: v.to(args.device) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            loss = pretrain_loss(model(batch), batch, hidden_weight=0.25)
        if not loss.isfinite().item():
            raise ValueError("Nonfinite position loss")
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total += loss.item()
        batches += 1
        if batches % 100 == 0:
            print(
                f"position train={train} batches={batches} mean={total / batches:.5f}", flush=True
            )
    if not batches:
        raise ValueError("No supervised position targets")
    return total / batches


def pretrain(args, train, validation, scope):
    # 第一阶段学习敌人位置分布，按验证损失最低的轮次保存编码器供 A2 迁移。
    model = STPretrainer().float().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    for epoch in range(args.epochs):
        loss = position_pass(args, model, train, epoch, optimizer)
        # 固定验证采样为第 0 轮，并在验证结束后恢复随机数状态，以免改变后续训练序列。
        devices = [torch.cuda.current_device()] if args.device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            validation_loss = position_pass(args, model, validation, 0)
        improved = validation_loss < best
        if improved:
            best = validation_loss
            save(
                args,
                model,
                kind="pretrain",
                scope=scope,
                epoch=epoch,
                hidden_weight=0.25,
                encoder=model.encoder.state_dict(),
                validation_loss=best,
            )
        record(args, epoch=epoch, train_loss=loss, validation_loss=validation_loss, best=improved)


def load_a2(path, scope, *, initialize):
    # 核对检查点类型、观测版本和比赛划分，避免把参与过预训练的比赛用作验证。
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    kind = "pretrain" if initialize else "defense"
    if (
        checkpoint.get("version") != 2
        or checkpoint.get("kind") != kind
        or checkpoint.get("scope") != scope
    ):
        raise ValueError(f"Expected {kind} checkpoint with matching split and input contract")
    model = STDefense().float()
    # 开始微调时仅迁移编码器，重新学习受袭分类头。单独评估时需加载完整的 A2 权重。
    if initialize:
        model.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    else:
        if checkpoint.get("mode") != "A2" or checkpoint.get("protocol") != POLICY:
            raise ValueError("Expected a v2-fight-site A2 model")
        model.load_state_dict(checkpoint["model"], strict=True)
    model.configure("A2")
    return model


def evaluate(args, model, cache, indices, validation):
    # 在所有合格验证窗口上按原始分数计算排序指标。AP 和 ROC-AUC 都无需先设置提醒阈值。
    scores = a2.score_rows(model, cache, indices, validation, args.device, args.window_batch_size)
    labels = validation[LABEL].to_numpy()
    logits = scores["score"].to_numpy()
    return scores, {
        "rows": len(scores),
        "ap": float(average_precision_score(labels, logits)),
        "roc_auc": float(roc_auc_score(labels, logits)),
    }


def defense(args, train, validation, scope):
    # 第二阶段支持从位置模型微调，也支持只读取已训练的 A2 进行验证。
    fit = args.command == "train"
    model = load_a2(args.checkpoint, scope, initialize=fit).to(args.device)
    source = digest(args.checkpoint)
    tables = args.tables or args.data
    # 验证集保留自然正负比例，训练集则每轮使用一张重新分层抽样的表。
    natural_path = tables / "validation_natural.parquet"
    natural = decisions(natural_path, "validation", validation)
    paths = [tables / f"train_{i:02}.parquet" for i in range(args.epochs)] if fit else []
    epochs = [decisions(file, "train", train) for file in paths]
    # 训练与验证共用无标签的观测缓存。索引列表的最后一项始终指向固定验证集。
    unique, indices = a2.index_observations([*epochs, natural])
    print(f"Building cache for {len(unique)} unique observations", flush=True)
    cache = build_cache(args.data, unique, device=args.device, progress=None)
    a2.check_observations(args.data, model, cache, natural.head(1), indices[-1][:1], args.device)
    if not fit:
        scores, metrics = evaluate(args, model, cache, indices[-1], natural)
        scores.write_parquet(args.out / "validation.parquet")
        record(args, model_sha256=source, **metrics)
        return
    manifest = table_digest([*paths, natural_path])
    a2.check_observations(args.data, model, cache, epochs[0].head(1), indices[0][:1], args.device)
    generator = torch.Generator().manual_seed(args.seed)
    optimizer = a2.optimizer_for(model)
    best = -1
    for epoch, rows in enumerate(epochs):
        loss = a2.fit_epoch(
            model,
            optimizer,
            cache,
            indices[epoch],
            rows,
            args.device,
            args.batch_size,
            generator,
            micro_batch_size=args.micro_batch_size,
        )
        scores, metrics = evaluate(args, model, cache, indices[-1], natural)
        # 正例较少时更关注高分区间的精确率和召回率。仅在 AP 严格提高时保存权重和对应预测。
        improved = metrics["ap"] > best
        if improved:
            best = metrics["ap"]
            save(
                args,
                model,
                kind="defense",
                protocol=POLICY,
                mode="A2",
                scope=scope,
                epoch=epoch,
                validation_ap=best,
                manifest_sha256=manifest,
                pretraining_sha256=source,
            )
            scores.write_parquet(args.out / "validation-best.parquet")
        record(args, epoch=epoch, train_loss=loss, best=improved, **metrics)


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu or install a CUDA-enabled PyTorch.")
    # 固定随机种子并记录比赛划分指纹，供后续阶段校验输入与预训练时一致。
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    train, validation = split_rows(args.matches or args.data / "matches.csv")
    scope = scope_for(train, validation)
    config = {k: v for k, v in vars(args).items() if isinstance(v, (str, int))}
    (args.out / "config.json").write_text(
        json.dumps({**config, "torch": torch.__version__, "scope": scope}, indent=2),
        encoding="utf-8",
    )
    if args.command == "pretrain":
        pretrain(args, train, validation, scope)
    else:
        defense(args, train, validation, scope)
