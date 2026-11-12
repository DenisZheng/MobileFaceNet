"""Pure-Python learning-rate schedule helpers (no PyTorch dependency)."""


def learning_rate_at_step(global_step, schedule_steps_per_epoch, base_lr,
                          milestones=(10, 20, 30, 40), gamma=0.1,
                          warmup_steps=0):
    """Return LR for the optimizer update at zero-based ``global_step``.

    Milestones are expressed in reference/full-data epochs via
    ``schedule_steps_per_epoch``. This is intentionally independent of the
    length of a diagnostic subset DataLoader.
    """
    if global_step < 0:
        raise ValueError("global_step must be non-negative")
    if schedule_steps_per_epoch <= 0:
        raise ValueError("schedule_steps_per_epoch must be positive")
    if base_lr <= 0:
        raise ValueError("base_lr must be positive")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")

    if warmup_steps:
        warmup_factor = min(float(global_step + 1) / float(warmup_steps), 1.0)
    else:
        warmup_factor = 1.0

    completed_milestones = sum(
        global_step >= int(epoch) * schedule_steps_per_epoch
        for epoch in milestones
    )
    return float(base_lr) * warmup_factor * (float(gamma) ** completed_milestones)
