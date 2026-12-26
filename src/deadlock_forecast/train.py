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
    line = json.dumps(values, allow_nan=False)
    print(line, flush=True)
    with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as output:
        output.write(line + "\n")


def save(args, model, **fields):
    target = args.out / "model.pt"
    temp = target.with_suffix(".tmp")
    torch.save({"version": 2, "model": model.state_dict(), **fields}, temp)
    temp.replace(target)


def position_pass(args, model, games, epoch, optimizer=None):
    train = optimizer is not None
    dataset = PretrainDataset(args.data, games, seed=args.seed, diagnostics=not train)
    dataset.set_epoch(epoch)
    loader = DataLoader(dataset, batch_size=args.batch_size)
    model.train(train)
    total = batches = 0
    for batch in loader:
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
    model = STPretrainer().float().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    for epoch in range(args.epochs):
        loss = position_pass(args, model, train, epoch, optimizer)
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
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    kind = "pretrain" if initialize else "defense"
    if (
        checkpoint.get("version") != 2
        or checkpoint.get("kind") != kind
        or checkpoint.get("scope") != scope
    ):
        raise ValueError(f"Expected {kind} checkpoint with matching split and input contract")
    model = STDefense().float()
    if initialize:
        model.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    else:
        if checkpoint.get("mode") != "A2" or checkpoint.get("protocol") != POLICY:
            raise ValueError("Expected a v2-fight-site A2 model")
        model.load_state_dict(checkpoint["model"], strict=True)
    model.configure("A2")
    return model


def evaluate(args, model, cache, indices, validation):
    scores = a2.score_rows(model, cache, indices, validation, args.device, args.window_batch_size)
    labels = validation[LABEL].to_numpy()
    logits = scores["score"].to_numpy()
    return scores, {
        "rows": len(scores),
        "ap": float(average_precision_score(labels, logits)),
        "roc_auc": float(roc_auc_score(labels, logits)),
    }


def defense(args, train, validation, scope):
    fit = args.command == "train"
    model = load_a2(args.checkpoint, scope, initialize=fit).to(args.device)
    source = digest(args.checkpoint)
    tables = args.tables or args.data
    natural_path = tables / "validation_natural.parquet"
    natural = decisions(natural_path, "validation", validation)
    paths = [tables / f"train_{i:02}.parquet" for i in range(args.epochs)] if fit else []
    epochs = [decisions(file, "train", train) for file in paths]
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
