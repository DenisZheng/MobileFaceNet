"""Training V2.2: controlled LR/WD ablations and channel-health monitoring.

This is an additive entry point. It leaves train.py, model architecture,
preprocessing, 128-D embedding, export interfaces, and existing checkpoints
unchanged.
"""
import argparse
import logging
import os
import random
from pathlib import Path


def parse_args():
    """Parse CLI options without importing any training dependencies.

    argparse handles --help by exiting here, before main() loads PyTorch,
    torchvision, scikit-image, TensorBoard, the dataset, or model modules.
    """
    parser = argparse.ArgumentParser(description="MobileFaceNet Training V2.2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--end-epoch", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Optional absolute optimizer-update cap; 0 means no cap")
    parser.add_argument("--base-lr", type=float, default=0.1,
                        help="LR at reference batch size; default LR is linearly scaled")
    parser.add_argument("--reference-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=None,
                        help="Explicit LR override; otherwise base-lr * batch/reference-batch")
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="Linear warmup updates; 0 disables warmup for clean ablation")
    parser.add_argument("--milestones", type=int, nargs="+", default=[10, 20, 30, 40],
                        help="LR decay milestones in schedule epochs")
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=4e-5,
                        help="Decay for ordinary convolution weights and ArcFace head")
    parser.add_argument("--conv3-weight-decay", type=float, default=4e-4)
    parser.add_argument("--bn-weight-decay", type=float, default=0.0)
    parser.add_argument("--bias-weight-decay", type=float, default=0.0,
                        help="Decay for Conv biases other than conv3.bias")
    parser.add_argument("--conv3-bias-weight-decay", type=float, default=0.0,
                        help="V1 put conv3.bias in the conv3.parameters() group (4e-4)")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--print-freq", type=int, default=100)
    parser.add_argument("--health-interval", type=int, default=5000,
                        help="Health report interval in optimizer updates; 0 disables")
    parser.add_argument("--health-probe-batch", type=int, default=64,
                        help="Number of evenly spaced full-dataset samples used by the fixed activation probe")
    parser.add_argument("--gamma-threshold", type=float, default=0.01)
    parser.add_argument("--var-eps-ratio", type=float, default=10.0)
    parser.add_argument("--weight-relative-threshold", type=float, default=1e-6)
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--loss-gamma", type=float, default=2.0)
    parser.add_argument("--margin-m", type=float, default=0.5)
    parser.add_argument("--margin-s", type=float, default=64.0)
    parser.add_argument("--easy-margin", action="store_true")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume only from a complete-epoch Training V2 checkpoint")
    parser.add_argument("--output-dir", type=str, default="runs/training_v2")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_logger(output_dir):
    logger = logging.getLogger("mobilefacenet.training_v2")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(Path(output_dir) / "training.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def set_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def save_v2_checkpoint(path, epoch, global_step, best_acc, epochs_since_improvement,
                       model, metric_fc, optimizer, training_config, epoch_complete,
                       is_best=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "training_version": 2,
        "epoch": int(epoch),
        "epoch_complete": bool(epoch_complete),
        "global_step": int(global_step),
        "best_acc": float(best_acc),
        "acc": float(best_acc),
        "epochs_since_improvement": int(epochs_since_improvement),
        "model_state": unwrap_model(model).state_dict(),
        "metric_fc_state": unwrap_model(metric_fc).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "training_config": training_config,
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp_path)
    os.replace(temp_path, path)
    if is_best:
        best_path = path.with_name("BEST_checkpoint.tar")
        best_temp = best_path.with_suffix(best_path.suffix + ".tmp")
        torch.save(state, best_temp)
        os.replace(best_temp, best_path)



def make_fixed_probe_batch(dataset, batch_size):
    indices = select_probe_indices(len(dataset), batch_size)
    # Materialize once so every health report in an experiment uses identical
    # images/augmentations rather than the current random training batch.
    samples = [dataset[index] for index in indices]
    images = torch.stack([sample[0] for sample in samples]).to(device)
    labels = [int(sample[1]) for sample in samples]
    metadata = {
        "indices": indices,
        "labels": labels,
        "unique_labels": len(set(labels)),
        "batch_size": len(indices),
    }
    return images, metadata


def train_one_epoch(loader, model, metric_fc, criterion, optimizer, args,
                    base_lr, schedule_steps_per_epoch, global_step, epoch,
                    logger, health_path, writer, fixed_probe_batch,
                    max_updates_this_epoch=None):
    model.train()
    metric_fc.train()
    loss_sum = 0.0
    top5_sum = 0.0
    sample_count = 0
    processed_batches = 0
    last_lr = learning_rate_at_step(
        global_step, schedule_steps_per_epoch, base_lr,
        milestones=args.milestones, gamma=args.gamma,
        warmup_steps=args.warmup_steps,
    )

    for batch_index, (images, labels) in enumerate(loader):
        if max_updates_this_epoch is not None and processed_batches >= max_updates_this_epoch:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        last_lr = learning_rate_at_step(
            global_step, schedule_steps_per_epoch, base_lr,
            milestones=args.milestones, gamma=args.gamma,
            warmup_steps=args.warmup_steps,
        )
        set_optimizer_lr(optimizer, last_lr)

        features = model(images)
        logits = metric_fc(features, labels)
        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_gradient(optimizer, args.grad_clip)
        optimizer.step()
        global_step += 1
        processed_batches += 1

        batch_size = int(labels.size(0))
        loss_sum += float(loss.detach().item()) * batch_size
        top5_sum += float(accuracy(logits.detach(), labels, 5)) * batch_size / 100.0
        sample_count += batch_size

        if args.print_freq > 0 and batch_index % args.print_freq == 0:
            logger.info(
                "epoch=%d batch=%d/%d global_step=%d lr=%.8g loss=%.5f top5=%.3f%%",
                epoch, batch_index, len(loader), global_step, last_lr,
                float(loss.detach().item()), top5_sum / max(sample_count, 1) * 100.0,
            )

        if args.health_interval > 0 and global_step % args.health_interval == 0:
            report = collect_health_report(
                model, fixed_probe_batch, global_step, epoch,
                gamma_threshold=args.gamma_threshold,
                var_eps_ratio=args.var_eps_ratio,
                weight_relative_threshold=args.weight_relative_threshold,
            )
            append_jsonl(health_path, report)
            low_gamma = sum(
                item.get("gamma_below_threshold", 0)
                for item in report["parameters"]["batch_norm"].values()
            )
            low_var = sum(
                item.get("running_var_below_eps_ratio", 0)
                for item in report["parameters"]["batch_norm"].values()
            )
            zero_acts = sum(
                item.get("fully_zero_channels", 0)
                for item in report["activations"].values()
            )
            folded_layers = report["parameters"]["conv_bn_folded"]
            live_folded_channels = sum(item.get("live_channels", 0) for item in folded_layers.values())
            live_below_8_levels = sum(
                item.get("live_channels_below_8_levels", 0) for item in folded_layers.values()
            )
            logger.info(
                "health step=%d gamma_below=%d bn_var_below=%d zero_activation_channels=%d "
                "folded_live_channels=%d folded_live_below_8_levels=%d",
                global_step, low_gamma, low_var, zero_acts,
                live_folded_channels, live_below_8_levels,
            )
            writer.add_scalar("health/gamma_below_threshold", low_gamma, global_step)
            writer.add_scalar("health/bn_running_var_below_eps_ratio", low_var, global_step)
            writer.add_scalar("health/fully_zero_activation_channels", zero_acts, global_step)
            writer.add_scalar("health/folded_live_channels", live_folded_channels, global_step)
            writer.add_scalar("health/folded_live_channels_below_8_levels", live_below_8_levels, global_step)
            for layer_name, item in folded_layers.items():
                writer.add_scalar(
                    "health/quant_levels_below_8/{}".format(layer_name.replace('.', '/')),
                    item.get("live_channels_below_8_levels", 0), global_step,
                )

    epoch_complete = processed_batches == len(loader)
    return (
        loss_sum / max(sample_count, 1),
        top5_sum / max(sample_count, 1) * 100.0,
        global_step,
        last_lr,
        processed_batches,
        epoch_complete,
    )


def evaluate_and_checkpoint(epoch, epoch_complete, global_step, model, metric_fc,
                            optimizer, training_config, best_acc,
                            epochs_since_improvement, output_dir, writer, logger):
    lfw_acc, threshold = lfw_test(model)
    writer.add_scalar("model/lfw_acc", lfw_acc, global_step)
    writer.add_scalar("model/threshold", threshold, global_step)
    is_best = lfw_acc > best_acc
    if is_best:
        best_acc = lfw_acc
        epochs_since_improvement = 0
    else:
        epochs_since_improvement += 1
    save_v2_checkpoint(
        output_dir / "checkpoint.tar", epoch, global_step, best_acc,
        epochs_since_improvement, model, metric_fc, optimizer,
        training_config, epoch_complete=epoch_complete, is_best=is_best,
    )
    logger.info(
        "epoch=%d epoch_complete=%s global_step=%d lfw_acc=%.6f threshold=%.6f best=%.6f is_best=%s",
        epoch, epoch_complete, global_step, lfw_acc, threshold, best_acc, is_best,
    )
    return best_acc, epochs_since_improvement


def main():
    # Parse first. argparse exits immediately for --help, so this path remains
    # usable on lightweight developer machines without the training stack.
    args = parse_args()

    # Training-only dependencies are intentionally imported only after CLI
    # parsing. This keeps `python train_v2.py --help` independent of torch,
    # torchvision, scikit-image, TensorBoard, and the dataset.
    global np, torch, nn, device
    global accuracy, clip_gradient, load_checkpoint_file
    global lfw_test, append_jsonl, collect_health_report, unwrap_model
    global learning_rate_at_step, select_probe_indices

    try:
        import numpy as np
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
        from torch.utils.tensorboard import SummaryWriter

        from config import device
        from data_gen import ArcFaceDataset
        from facenet_utils import accuracy, clip_gradient, load_checkpoint_file
        from focal_loss import FocalLoss
        from lfw_eval import lfw_test
        from mobilefacenet import ArcMarginModel, MobileFaceNet
        from channel_health import append_jsonl, collect_health_report, unwrap_model
        from training_v2_optimizer import build_optimizer
        from training_v2_schedule import learning_rate_at_step
        from training_v2_probe import select_probe_indices
    except ModuleNotFoundError as exc:
        missing = exc.name or "unknown module"
        raise SystemExit(
            "Training dependencies are incomplete (missing module: {}). "
            "Install the repository requirements in the training environment "
            "before starting a run. The --help command does not require these packages."
            .format(missing)
        ) from exc
    if args.batch_size <= 0 or args.reference_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    if args.end_epoch <= 0 or args.num_workers < 0:
        raise ValueError("end-epoch must be positive and num-workers non-negative")
    if args.max_steps < 0:
        raise ValueError("max-steps must be non-negative")
    if args.gamma <= 0 or args.momentum <= 0 or args.momentum >= 1:
        raise ValueError("gamma must be positive and momentum must be in (0, 1) for Nesterov SGD")
    for name in ("weight_decay", "conv3_weight_decay", "bn_weight_decay",
                 "bias_weight_decay", "conv3_bias_weight_decay"):
        if getattr(args, name) < 0:
            raise ValueError("{} must be non-negative".format(name))
    if args.warmup_steps < 0 or args.health_interval < 0:
        raise ValueError("warmup-steps and health-interval must be non-negative")
    if (args.health_probe_batch <= 0 or args.gamma_threshold < 0
            or args.var_eps_ratio < 0 or args.weight_relative_threshold < 0):
        raise ValueError("health probe must be positive and thresholds must be non-negative")
    if (any(value <= 0 for value in args.milestones)
            or sorted(args.milestones) != args.milestones
            or len(set(args.milestones)) != len(args.milestones)):
        raise ValueError("milestones must be positive, strictly increasing, and unique")

    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((output_dir / name).exists() for name in (
            "checkpoint.tar", "BEST_checkpoint.tar", "channel_health.jsonl")):
        raise FileExistsError(
            "{} already contains training artifacts; use a fresh --output-dir or --resume".format(output_dir)
        )
    logger = make_logger(output_dir)
    writer = SummaryWriter(str(output_dir / "tensorboard"))

    from data_gen import ArcFaceDataset
    train_dataset = ArcFaceDataset("train")
    if len(train_dataset) < args.batch_size:
        raise ValueError("full training dataset must contain at least one full batch")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": False,
        "generator": loader_generator,
        "worker_init_fn": seed_worker,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    train_loader = DataLoader(train_dataset, **loader_kwargs)
    steps_per_epoch = len(train_loader)
    if steps_per_epoch <= 0:
        raise RuntimeError("training DataLoader is empty")
    # A/B/C/D arms always use the full dataset. Keep scheduler epochs tied to
    # the real full-data loader length; there is intentionally no subset mode.
    schedule_steps_per_epoch = steps_per_epoch
    if args.max_steps and args.end_epoch * steps_per_epoch < args.max_steps:
        raise ValueError("end-epoch is too small to reach max-steps with this loader")

    base_lr = args.lr if args.lr is not None else (
        args.base_lr * args.batch_size / float(args.reference_batch_size)
    )
    if base_lr <= 0:
        raise ValueError("learning rate must be positive")

    # The same seed and fixed probe materialization are used for all ablation arms.
    fixed_probe_batch, probe_metadata = make_fixed_probe_batch(train_dataset, args.health_probe_batch)
    logger.info(
        "health_probe batch=%d unique_labels=%d indices=%s",
        probe_metadata["batch_size"], probe_metadata["unique_labels"],
        probe_metadata["indices"],
    )
    model = MobileFaceNet().to(device)
    metric_args = argparse.Namespace(
        easy_margin=args.easy_margin,
        margin_m=args.margin_m,
        margin_s=args.margin_s,
    )
    metric_fc = ArcMarginModel(metric_args).to(device)
    optimizer = build_optimizer(model, metric_fc, args, base_lr)

    start_epoch = 0
    global_step = 0
    best_acc = float("-inf")
    epochs_since_improvement = 0
    training_config = {
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "dataset_size": len(train_dataset),
        "steps_per_epoch": steps_per_epoch,
        "schedule_steps_per_epoch": schedule_steps_per_epoch,
        "health_probe": probe_metadata,
        "base_lr": base_lr,
        "warmup_steps": args.warmup_steps,
        "milestones": list(args.milestones),
        "lr_gamma": args.gamma,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "conv3_weight_decay": args.conv3_weight_decay,
        "bn_weight_decay": args.bn_weight_decay,
        "bias_weight_decay": args.bias_weight_decay,
        "conv3_bias_weight_decay": args.conv3_bias_weight_decay,
        "reference_batch_size": args.reference_batch_size,
        "margin_m": args.margin_m,
        "margin_s": args.margin_s,
        "easy_margin": args.easy_margin,
        "focal_loss": args.focal_loss,
        "loss_gamma": args.loss_gamma,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "num_workers": args.num_workers,
    }

    if args.resume:
        checkpoint = load_checkpoint_file(args.resume)
        if checkpoint.get("training_version") != 2:
            raise ValueError("--resume requires a Training V2 checkpoint")
        if not checkpoint.get("epoch_complete", False):
            raise ValueError("cannot resume a max-steps checkpoint stopped mid-epoch; start a fresh run")
        previous_config = checkpoint.get("training_config", {})
        for key, value in training_config.items():
            if previous_config.get(key) != value:
                raise ValueError(
                    "resume config mismatch for {}: checkpoint={!r}, current={!r}".format(
                        key, previous_config.get(key), value
                    )
                )
        model.load_state_dict(checkpoint["model_state"])
        metric_fc.load_state_dict(checkpoint["metric_fc_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_acc = float(checkpoint["best_acc"])
        epochs_since_improvement = int(checkpoint["epochs_since_improvement"])
        if global_step != start_epoch * steps_per_epoch:
            raise ValueError("checkpoint global_step does not match completed epochs/data loader")
        logger.info("resumed from %s at epoch=%d global_step=%d", args.resume, start_epoch, global_step)

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        metric_fc = nn.DataParallel(metric_fc)

    criterion = (FocalLoss(gamma=args.loss_gamma) if args.focal_loss
                 else nn.CrossEntropyLoss()).to(device)
    health_path = output_dir / "channel_health.jsonl"
    logger.info(
        "device=%s full_dataset=%d batch=%d loader_steps_per_epoch=%d schedule_steps_per_epoch=%d max_steps=%d base_lr=%.8g",
        device, len(train_dataset), args.batch_size, steps_per_epoch,
        schedule_steps_per_epoch, args.max_steps, base_lr,
    )
    logger.info(
        "optimizer=SGD momentum=%.3f nesterov=True wd(conv=%.3g conv3=%.3g bn=%.3g bias=%.3g conv3_bias=%.3g arcface=%.3g) warmup_steps=%d",
        args.momentum, args.weight_decay, args.conv3_weight_decay,
        args.bn_weight_decay, args.bias_weight_decay,
        args.conv3_bias_weight_decay, args.weight_decay, args.warmup_steps,
    )

    try:
        for epoch in range(start_epoch, args.end_epoch):
            if args.max_steps and global_step >= args.max_steps:
                break
            remaining = args.max_steps - global_step if args.max_steps else None
            train_loss, train_top5, global_step, last_lr, processed, epoch_complete = train_one_epoch(
                train_loader, model, metric_fc, criterion, optimizer, args,
                base_lr, schedule_steps_per_epoch, global_step, epoch, logger,
                health_path, writer, fixed_probe_batch, remaining,
            )
            logger.info(
                "epoch=%d train_loss=%.6f train_top5=%.3f%% last_lr=%.8g processed_batches=%d/%d epoch_complete=%s",
                epoch, train_loss, train_top5, last_lr, processed, steps_per_epoch, epoch_complete,
            )
            writer.add_scalar("model/train_loss", train_loss, global_step)
            writer.add_scalar("model/train_top5", train_top5, global_step)
            writer.add_scalar("model/last_learning_rate", last_lr, global_step)

            best_acc, epochs_since_improvement = evaluate_and_checkpoint(
                epoch, epoch_complete, global_step, model, metric_fc, optimizer,
                training_config, best_acc, epochs_since_improvement,
                output_dir, writer, logger,
            )
            if not epoch_complete:
                logger.info("stopped at max_steps=%d inside epoch=%d; partial checkpoint is not resumable", args.max_steps, epoch)
                break
    finally:
        writer.close()
        logger.info("training exiting: global_step=%d best_lfw=%.6f", global_step, best_acc)
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


if __name__ == "__main__":
    main()
